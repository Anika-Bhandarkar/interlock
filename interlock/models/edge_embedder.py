"""CNN edge embedder: one vector per side of a piece, trained with a contrastive loss.

Where the EdgeComparator looks at two pieces at once (a seam window) and must run on every pair, the
embedder looks at one side of one piece at a time. A puzzle of N pieces needs 4N forward passes instead
of ~N^2, and the vectors can be handed to a transformer as per-piece tokens.

How a side is turned into an input (`edge_strips`):
    The piece is rotated so that side r faces right (pairs.rotate, same convention as RELATIONS), then we
    keep the columns around the cell edge: STRIP_INSIDE columns inside the cell plus all PAD columns
    outside it. That covers the picture near the seam and the whole tab or blank.
    Input is (4, B, STRIP_INSIDE + PAD): RGB plus the mask as alpha.

Why there are two heads ("plug" and "socket"):
    Matching sides are complements, not copies: one has a tab where the other has a blank, and once both
    are rotated to face right, B's strip is A's turned 180 degrees, so row k of A's strip meets row
    (B - 1 - k) of B's. Each side therefore gets two unit vectors:
      - out ("plug"): this side as seen from its own piece, rows in their natural order;
      - in ("socket"): computed from the feature map flipped top to bottom, so its rows line up with the
        rows of whatever piece sits against it.
    The match score is symmetric:
        score(a, b) = scale * (out_a . in_b + out_b . in_a) / 2
    so score(A's right, B's left) == score(B's left, A's right), and score_matrix's LEFT = RIGHT.T holds.

What gets stored per side: concat(out, in), 2 * dim numbers. embed_pieces returns (N, 4, 2 * dim) in
RELATIONS order (right, below, left, above). Turning a piece counter-clockwise by 90 degrees shifts that
order by one, so rotation is a cyclic shift of the 4 vectors.

One vector per piece (for the transformer, one token per piece): piece_vectors returns (N, 8 * dim), the 4
side vectors laid end to end. piece_sides undoes it, rotate_piece_vectors turns pieces without re-running the
CNN, and piece_pair_scores gives the same seam scores as embedding_score_matrix straight from piece vectors.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from interlock.data_collection.cutting import PAD
from interlock.data_collection.pairs import (
    can_fit,
    cell_size,
    neighbor_ids,
    opposite,
    rotate,
    side_types,
)
from interlock.models.edge_comparator import conv_block
from interlock.puzzle_config import CELL_SIZE, EMBED_DIM, PIECE_VECTOR_DIM, STRIP_INSIDE

# STRIP_INSIDE: columns kept inside the cell; tabs and blanks reach ~12 px, so 24 covers both plus color.
# DEFAULT_CELL: the standard cell size (IMAGE_SIZE / grid). All three come from interlock/puzzle_config.py.
DEFAULT_CELL = CELL_SIZE
STRIP_SHAPE = (DEFAULT_CELL + 2 * PAD, STRIP_INSIDE + PAD)  # (B, W) of an edge_strips crop at DEFAULT_CELL
INITIAL_TEMPERATURE = 0.07


# ------------------------------------------------------------------ inputs


def edge_strips(pieces: np.ndarray, masks: np.ndarray, inside: int = STRIP_INSIDE) -> np.ndarray:
    """(N, 4, 4, B, inside + PAD) uint8: for each piece and each side r (RELATIONS order), the piece turned so
    side r faces right, cropped to the columns around the cell edge. Channels: RGB, mask (0/255)."""
    box = masks.shape[1]
    cell = cell_size(box)
    if not 1 <= inside <= cell:
        raise ValueError(f"inside must be between 1 and {cell}, got {inside}")
    rgba = np.concatenate([pieces, masks[..., None].astype(np.uint8) * 255], axis=-1)  # (N, B, B, 4)
    start = PAD + cell - inside
    sides = [rotate(rgba, relation)[:, :, start:] for relation in range(4)]  # each (N, B, W, 4)
    return np.ascontiguousarray(np.stack(sides, axis=1).transpose(0, 1, 4, 2, 3))


def edge_partners(positions: np.ndarray) -> np.ndarray:
    """(N, 4) int: for side r of piece i, the edge index (piece * 4 + side) of the side it meets, or -1 on
    the border. Edge e = 4 * piece + side, matching edge_strips(...).reshape(-1, ...)."""
    partners = np.full((len(positions), 4), -1, dtype=np.int64)
    for relation in range(4):
        for piece_id, neighbor_id in neighbor_ids(positions, relation).items():
            partners[piece_id, relation] = 4 * neighbor_id + opposite(relation)
    return partners


# ------------------------------------------------------------------ model


class EdgeEmbedder(nn.Module):
    """Embeds one side of a piece (an edge_strips crop) as concat(out, in), each a unit vector of `dim`.

    Args:
        width: channels in the first conv block (doubles in each of the 3 blocks).
        dim: size of each of the two vectors; a side is 2 * dim numbers.
        input_shape: (B, STRIP_INSIDE + PAD) of a strip; STRIP_SHAPE for the standard puzzle format.
    """

    def __init__(self, width: int = 16, dim: int = EMBED_DIM, input_shape: tuple[int, int] = STRIP_SHAPE):
        super().__init__()
        self.config = {"width": width, "dim": dim, "input_shape": tuple(input_shape)}
        self.dim = dim
        self.features = nn.Sequential(conv_block(4, width), conv_block(width, 2 * width), conv_block(2 * width, 4 * width))
        with torch.no_grad():
            num_features = self.features(torch.zeros(1, 4, *input_shape)).numel()
        # flatten rather than pool: where along the side a color or a tab sits is the evidence
        self.head_out = self._head(num_features, dim)
        self.head_in = self._head(num_features, dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / INITIAL_TEMPERATURE)))

    @staticmethod
    def _head(num_features: int, dim: int) -> nn.Sequential:
        return nn.Sequential(nn.Flatten(), nn.Linear(num_features, 256), nn.ReLU(inplace=True), nn.Linear(256, dim))

    @property
    def scale(self) -> torch.Tensor:
        """1 / temperature, kept in [1, 100] so the logits can't blow up."""
        return self.log_scale.clamp(0.0, math.log(100.0)).exp()

    def forward(self, strips: torch.Tensor) -> torch.Tensor:
        """strips: (n, 4, H, W), uint8 from edge_strips or float in [0, 1]. Returns (n, 2 * dim)."""
        x = strips.float().div(255) if strips.dtype == torch.uint8 else strips
        features = self.features(x)
        out = F.normalize(self.head_out(features), dim=-1)
        socket = F.normalize(self.head_in(features.flip(-2)), dim=-1)  # rows lined up with the facing piece
        return torch.cat([out, socket], dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """(n, m) match similarity in [-1, 1], before the temperature. Symmetric in a, b."""
        out_a, in_a = a.split(self.dim, dim=-1)
        out_b, in_b = b.split(self.dim, dim=-1)
        return 0.5 * (out_a @ in_b.T + in_a @ out_b.T)

    def pair_scores(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """(n, m) logits that side a[k] meets side b[l]. a: (n, 2 * dim), b: (m, 2 * dim). Symmetric in a, b."""
        return self.scale * self.similarity(a, b)


# ------------------------------------------------------------------ loss


def contrastive_loss(
    model: EdgeEmbedder,
    embeddings: torch.Tensor,
    partners: torch.Tensor,
    candidate_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """InfoNCE over the sides of one puzzle.

    Every side with a partner is an anchor; its partner is the positive and every other side of the puzzle
    (other pieces' sides, its own piece's other sides, border sides) is a negative. Because the score is
    symmetric, each true seam is trained from both of its sides.

    Args:
        embeddings: (E, 2 * dim) for all E = 4N sides of a puzzle, edge e = 4 * piece + side.
        partners: (E,) edge index of each side's true partner, -1 for border sides.
        candidate_mask: optional (E, E) bool, False for candidates to leave out (e.g. shapes that can't fit).
    Returns:
        (loss, top-1 accuracy of the anchors).
    """
    logits = model.pair_scores(embeddings, embeddings)
    excluded = torch.eye(len(embeddings), dtype=torch.bool, device=logits.device)  # a side never meets itself
    if candidate_mask is not None:
        excluded |= ~candidate_mask
    logits = logits.masked_fill(excluded, float("-inf"))
    anchors = partners >= 0
    logits, targets = logits[anchors], partners[anchors]
    if torch.isinf(logits.gather(1, targets[:, None])).any():
        # e.g. a shape mask on square pieces (all sides FLAT), or side_types misreading a mask
        raise ValueError("candidate_mask rules out a true partner; the loss would be inf")
    loss = F.cross_entropy(logits, targets)
    accuracy = (logits.argmax(dim=1) == targets).float().mean()
    return loss, accuracy


TRIPLET_MINING = ("semihard", "hard", "all")


def triplet_loss(
    model: EdgeEmbedder,
    embeddings: torch.Tensor,
    partners: torch.Tensor,
    margin: float = 0.2,
    mining: str = "semihard",
    candidate_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triplet margin loss over the sides of one puzzle: (anchor, its partner, a wrong side).

    Wants similarity(anchor, partner) >= similarity(anchor, wrong) + margin, on the unscaled similarity in
    [-1, 1] (so the learned temperature can't satisfy the margin by itself; it isn't trained by this loss).
    Anchors and candidates are the same as contrastive_loss. Which wrong side each anchor is paired with:
      - "semihard" (FaceNet): the hardest wrong side that still scores below the partner; the hardest overall
        if none does. Hard enough to teach, without the noisy early gradients of pure hardest mining.
      - "hard": always the hardest wrong side.
      - "all": every wrong side that violates the margin, averaged ("batch-all").
    Returns (loss, top-1 accuracy of the anchors), like contrastive_loss.
    """
    if mining not in TRIPLET_MINING:
        raise ValueError(f"mining must be one of {TRIPLET_MINING}, got {mining!r}")
    sims = model.similarity(embeddings, embeddings)
    excluded = torch.eye(len(embeddings), dtype=torch.bool, device=sims.device)
    if candidate_mask is not None:
        excluded |= ~candidate_mask
    anchors = partners >= 0
    sims, excluded, targets = sims[anchors], excluded[anchors], partners[anchors]
    if excluded.gather(1, targets[:, None]).any():
        raise ValueError("candidate_mask rules out a true partner")
    positive = sims.gather(1, targets[:, None])  # (A, 1)
    negative = excluded.clone()
    negative.scatter_(1, targets[:, None], True)  # True = not a negative
    negatives = sims.masked_fill(negative, float("-inf"))  # (A, E) similarity of each wrong side

    if mining == "all":
        violations = (margin + negatives - positive).clamp(min=0)  # -inf entries give 0
        active = violations > 0
        loss = violations.sum() / active.sum().clamp(min=1)
    else:
        hardest = negatives.max(dim=1).values
        if mining == "semihard":
            below = negatives.masked_fill(negatives >= positive, float("-inf")).max(dim=1).values
            hardest = torch.where(torch.isfinite(below), below, hardest)
        loss = (margin + hardest - positive.squeeze(1)).clamp(min=0).mean()

    accuracy = (sims.masked_fill(excluded, float("-inf")).argmax(dim=1) == targets).float().mean()
    return loss, accuracy


def shape_candidates(types: np.ndarray) -> np.ndarray:
    """(E, E) bool: sides that could meet by shape (a tab facing a blank). types: (N, 4) from side_types."""
    flat = types.reshape(-1).astype(np.int64)
    return np.outer(flat, flat) == -1


# ------------------------------------------------------------------ using a trained model


@torch.no_grad()
def embed_pieces(model: EdgeEmbedder, pieces: np.ndarray, masks: np.ndarray, batch_size: int = 512) -> torch.Tensor:
    """(N, 4, 2 * dim) float tensor on the model's device: every side of every piece, RELATIONS order.

    This is the input for the transformer: one token per piece (flatten the 4 sides) or one per side.
    """
    model.eval()
    device = next(model.parameters()).device
    strips = torch.from_numpy(edge_strips(pieces, masks)).flatten(0, 1)  # (4N, 4, H, W)
    vectors = [model(strips[start : start + batch_size].to(device)) for start in range(0, len(strips), batch_size)]
    return torch.cat(vectors).view(len(pieces), 4, -1)


# ------------------------------------------------------------------ one vector per piece
#
# A piece vector is its 4 side vectors laid end to end, in RELATIONS order:
#     [ right.out | right.in | below.out | below.in | left.out | left.in | above.out | above.in ]
# 8 * dim numbers (512 for dim = 64). Nothing is lost, so seam scores computed from piece vectors are exactly
# the ones from embed_pieces, and turning a piece is a cyclic shift of the 4 blocks (rotate_piece_vectors).


@torch.no_grad()
def piece_vectors(model: EdgeEmbedder, pieces: np.ndarray, masks: np.ndarray, batch_size: int = 512) -> torch.Tensor:
    """(N, 4 * 2 * dim): one vector per piece holding all 4 of its sides, for the transformer (one token each)."""
    return embed_pieces(model, pieces, masks, batch_size).flatten(1)


def piece_sides(vectors: torch.Tensor) -> torch.Tensor:
    """(N, 4, 2 * dim) side vectors of (N, 8 * dim) piece vectors, RELATIONS order. Inverse of flatten(1)."""
    if vectors.shape[-1] % 4:
        raise ValueError(f"piece vectors must have a multiple of 4 numbers, got {vectors.shape[-1]}")
    return vectors.unflatten(-1, (4, -1))


def rotate_piece_vectors(vectors: torch.Tensor, quarter_turns: int) -> torch.Tensor:
    """Piece vectors of the same pieces turned counter-clockwise by quarter_turns * 90 degrees.

    Turning counter-clockwise by 90 brings the old "below" side to the right, so new side r = old side r + k.
    Equals piece_vectors of the turned pieces (up to float error), with no forward pass.
    """
    return piece_sides(vectors).roll(-quarter_turns, dims=-2).flatten(-2)


def piece_pair_scores(model: EdgeEmbedder, vectors: torch.Tensor, relation: int) -> torch.Tensor:
    """(N, N) logits from piece vectors: [i, j] scores piece j as piece i's RELATIONS[relation] neighbor.

    Same numbers as embedding_score_matrix before masking: side `relation` of i against the facing side of j.
    """
    sides = piece_sides(vectors)
    return model.pair_scores(sides[:, relation], sides[:, opposite(relation)])


@torch.no_grad()
def embedding_score_matrix(
    model: EdgeEmbedder, pieces: np.ndarray, masks: np.ndarray, shape_mask: bool = True
) -> np.ndarray:
    """(4, N, N) float32 logits, a drop-in replacement for edge_comparator.score_matrix.

    logits[r, i, j] scores piece j as piece i's RELATIONS[r] neighbor: side r of i against side r + 2 of j.
    i == j is -inf, and so are pairs whose shapes can't interlock when shape_mask is set (as score_matrix).
    Use shape_mask=False for square pieces: their sides are all FLAT, so nothing would be left.
    """
    embeddings = embed_pieces(model, pieces, masks)
    num_pieces = len(pieces)
    types = side_types(masks)
    logits = np.empty((4, num_pieces, num_pieces), dtype=np.float32)
    for relation in range(4):
        scores = model.pair_scores(embeddings[:, relation], embeddings[:, opposite(relation)]).float().cpu().numpy()
        if shape_mask:
            scores[~can_fit(types, relation)] = -np.inf
        np.fill_diagonal(scores, -np.inf)
        logits[relation] = scores
    return logits


def save_embedder(model: EdgeEmbedder, path: str | Path, **extra) -> None:
    """Save weights and config (plus any extra plain values, e.g. metrics) so load_embedder can rebuild it."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save({"config": model.config, "state_dict": state_dict, **extra}, path)


def load_embedder(path: str | Path, device: str | torch.device = "cpu") -> EdgeEmbedder:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = EdgeEmbedder(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def check_standard_format(model: EdgeEmbedder) -> None:
    """Raise if a (loaded) embedder doesn't match interlock/puzzle_config.py: its strip shape must be STRIP_SHAPE
    and its piece vectors PIECE_VECTOR_DIM long. Catches old checkpoints and config edits made after training."""
    problems = []
    if tuple(model.config["input_shape"]) != STRIP_SHAPE:
        problems.append(f"input_shape {tuple(model.config['input_shape'])} != STRIP_SHAPE {STRIP_SHAPE}")
    if 8 * model.dim != PIECE_VECTOR_DIM:
        problems.append(f"piece vector size {8 * model.dim} != PIECE_VECTOR_DIM {PIECE_VECTOR_DIM}")
    if problems:
        raise ValueError("embedder doesn't match puzzle_config.py (retrain it): " + "; ".join(problems))
