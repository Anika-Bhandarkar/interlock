"""Puzzle solver transformer: frozen piece vectors in, one piece per grid slot out (raster order).

Pipeline for a fixed grid of R x C = N pieces:
    1. Frozen piece embedder (EdgeEmbedder.piece_vectors): one vector per piece, given here as input.
       The pieces arrive shuffled.
    2. Encoder: transformer over the N piece vectors with NO positional encoding, so the output does not
       depend on the order the pieces come in. Gives N contextual piece vectors.
    3. Slot encoding: learned row embedding + learned column embedding, one vector per grid slot.
    4. Decoder: runs over the N slots in raster order (along a row, then the next row). Input at step t is
       slot_enc[t] + the vector of the piece placed in slot t - 1 (a learned start vector at t = 0).
       Causal self-attention (sees only earlier slots) and cross-attention over the encoder outputs.
    5. Pointer head: at step t, scores every encoder piece vector against the decoder output. Softmax over
       the N pieces; pieces already placed are masked out.
    6. Neighbor head (auxiliary): on the encoder outputs, classifies every ordered pair (A, B) as
       0 = none, 1 = B is right of A, 2 = B is below A.

Training (forward_train / training_loss):
    - Teacher forcing: the decoder gets the true previous pieces, so all N steps run in one parallel pass.
    - Scheduled sampling (two-pass, Mihaylova & Liu 2019): a first pass without gradients predicts a piece
      for every slot; then each previous-piece input is swapped for the model's own pick with probability p.
      The second pass is the one trained. p ramps up over training (see scheduled_sampling_prob).
    - Loss = pointer cross-entropy + neighbor_weight * neighbor-head cross-entropy.

Inference (beam_search): run the encoder once, then fill slots one at a time feeding the model's own picks
back in, keeping the top k partial puzzles. k = 1 is greedy.

Shapes use B = batch, N = pieces = slots, D = input vector size, d = model width.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from interlock.puzzle_config import GRID_COLS, GRID_ROWS, PIECE_VECTOR_DIM

NONE, RIGHT, BELOW = 0, 1, 2  # neighbor head classes


@dataclass
class SolverConfig:
    rows: int = GRID_ROWS  # defaults: the standard format in interlock/puzzle_config.py
    cols: int = GRID_COLS
    input_dim: int = PIECE_VECTOR_DIM  # size of a frozen piece vector (8 * EdgeEmbedder.dim)
    d_model: int = 256
    num_heads: int = 8
    encoder_layers: int = 4
    decoder_layers: int = 4
    ff_dim: int = 1024
    dropout: float = 0.1

    @property
    def num_pieces(self) -> int:
        return self.rows * self.cols


class PuzzleTransformer(nn.Module):
    def __init__(self, config: SolverConfig):
        super().__init__()
        self.config = config
        d = config.d_model

        # piece vectors -> model width (no positional encoding: the pieces are a set)
        self.input_proj = nn.Sequential(nn.Linear(config.input_dim, d), nn.LayerNorm(d))
        encoder_layer = nn.TransformerEncoderLayer(
            d, config.num_heads, config.ff_dim, config.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, config.encoder_layers, enable_nested_tensor=False)
        self.encoder_norm = nn.LayerNorm(d)

        # learned 2D slot encoding: row embedding + column embedding
        self.row_embedding = nn.Embedding(config.rows, d)
        self.col_embedding = nn.Embedding(config.cols, d)
        self.register_buffer("slot_rows", torch.arange(config.num_pieces) // config.cols, persistent=False)
        self.register_buffer("slot_cols", torch.arange(config.num_pieces) % config.cols, persistent=False)

        # decoder input: slot encoding + projected vector of the previous piece (start vector at t = 0)
        self.prev_piece_proj = nn.Linear(d, d)
        self.start_vector = nn.Parameter(torch.zeros(d))
        decoder_layer = nn.TransformerDecoderLayer(
            d, config.num_heads, config.ff_dim, config.dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, config.decoder_layers)
        self.decoder_norm = nn.LayerNorm(d)

        # pointer head: scaled dot product between decoder output (query) and encoder pieces (keys)
        self.pointer_query = nn.Linear(d, d)
        self.pointer_key = nn.Linear(d, d)

        # neighbor head: one bilinear score per relation (right, below); "none" is a learned scalar logit
        self.neighbor_left = nn.Linear(d, 2 * d)
        self.neighbor_right = nn.Linear(d, 2 * d)
        self.none_logit = nn.Parameter(torch.zeros(()))

        self.register_buffer(
            "causal_mask", nn.Transformer.generate_square_subsequent_mask(config.num_pieces), persistent=False
        )
        nn.init.normal_(self.start_vector, std=0.02)

    # ------------------------------------------------------------------ parts

    def encode(self, pieces: torch.Tensor) -> torch.Tensor:
        """pieces: (B, N, D) shuffled piece vectors. Returns (B, N, d) contextual piece vectors."""
        return self.encoder_norm(self.encoder(self.input_proj(pieces)))

    def slot_encoding(self, num_steps: int) -> torch.Tensor:
        """(num_steps, d) encodings of the first num_steps slots in raster order."""
        return self.row_embedding(self.slot_rows[:num_steps]) + self.col_embedding(self.slot_cols[:num_steps])

    def decoder_inputs(self, memory: torch.Tensor, prev_pieces: torch.Tensor) -> torch.Tensor:
        """prev_pieces: (B, T) index of the piece in slot t - 1 for each step t; entry 0 is ignored (start).

        Returns (B, T, d) decoder inputs.
        """
        batch, steps = prev_pieces.shape
        gathered = memory.gather(1, prev_pieces.clamp(min=0)[..., None].expand(-1, -1, memory.shape[-1]))
        prev = self.prev_piece_proj(gathered[:, 1:])
        start = self.start_vector.expand(batch, 1, -1)  # step 0 has no previous piece
        return torch.cat([start, prev], dim=1) + self.slot_encoding(steps)

    def decode(self, memory: torch.Tensor, prev_pieces: torch.Tensor) -> torch.Tensor:
        """Runs the decoder over steps 0..T-1. Returns (B, T, d)."""
        steps = prev_pieces.shape[1]
        x = self.decoder_inputs(memory, prev_pieces)
        x = self.decoder(x, memory, tgt_mask=self.causal_mask[:steps, :steps], tgt_is_causal=True)
        return self.decoder_norm(x)

    def pointer_logits(self, decoded: torch.Tensor, memory: torch.Tensor, placed: torch.Tensor) -> torch.Tensor:
        """decoded: (B, T, d), memory: (B, N, d), placed: (B, T, N) bool, True = already used at that step.

        Returns (B, T, N) logits over pieces, -inf where placed.
        """
        query = self.pointer_query(decoded)
        key = self.pointer_key(memory)
        logits = query @ key.transpose(1, 2) / math.sqrt(query.shape[-1])
        return logits.masked_fill(placed, float("-inf"))

    def neighbor_logits(self, memory: torch.Tensor) -> torch.Tensor:
        """(B, N, N, 3) logits for each ordered pair (A, B): none / B right of A / B below A."""
        batch, n, d = memory.shape
        left = self.neighbor_left(memory).view(batch, n, 2, d)
        right = self.neighbor_right(memory).view(batch, n, 2, d)
        relation_scores = torch.einsum("bird,bjrd->bijr", left, right) / math.sqrt(d)  # (B, N, N, 2)
        none = self.none_logit.expand(batch, n, n, 1)
        return torch.cat([none, relation_scores], dim=-1)

    # ------------------------------------------------------------------ training

    def forward_train(
        self, pieces: torch.Tensor, targets: torch.Tensor, sampling_prob: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher forcing, with scheduled sampling when sampling_prob > 0.

        pieces: (B, N, D) shuffled piece vectors. targets: (B, N) index into the shuffled pieces of the piece
        that belongs in each slot (raster order). Returns pointer logits (B, N, N) and neighbor logits
        (B, N, N, 3).
        """
        memory = self.encode(pieces)
        placed = placed_masks(targets)
        prev_pieces = shift_right(targets)

        if sampling_prob > 0:
            # pass 1: predictions with the true prefix, no gradient
            with torch.no_grad():
                first_logits = self.pointer_logits(self.decode(memory, prev_pieces), memory, placed)
                predicted = first_logits.argmax(-1)  # (B, N)
            # pass 2: swap each previous-piece input for the model's own pick with probability p
            use_own = torch.rand(prev_pieces.shape, device=pieces.device) < sampling_prob
            use_own[:, 0] = False
            prev_pieces = torch.where(use_own, shift_right(predicted), prev_pieces)

        logits = self.pointer_logits(self.decode(memory, prev_pieces), memory, placed)
        return logits, self.neighbor_logits(memory)

    # ------------------------------------------------------------------ inference

    @torch.no_grad()
    def beam_search(self, pieces: torch.Tensor, beam_size: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
        """Fills the slots in raster order, keeping the top beam_size partial puzzles.

        pieces: (B, N, D). Returns (B, N) predicted piece index per slot and (B,) sum of log probabilities.
        beam_size = 1 is greedy decoding. Each beam keeps its own mask of placed pieces, so a piece is used once.
        """
        batch, n, _ = pieces.shape
        k = min(beam_size, n)
        memory = self.encode(pieces)
        beam_memory = memory.repeat_interleave(k, dim=0)  # (B*k, N, d)

        chosen = torch.zeros(batch, k, 0, dtype=torch.long, device=pieces.device)
        scores = torch.full((batch, k), float("-inf"), device=pieces.device)
        scores[:, 0] = 0.0  # start from one empty partial puzzle
        placed = torch.zeros(batch, k, n, dtype=torch.bool, device=pieces.device)

        for step in range(n):
            prev = torch.cat([torch.zeros(batch, k, 1, dtype=torch.long, device=pieces.device), chosen], dim=2)
            decoded = self.decode(beam_memory, prev.view(batch * k, step + 1))[:, -1:]  # (B*k, 1, d)
            logits = self.pointer_logits(decoded, beam_memory, placed.view(batch * k, 1, n)).view(batch, k, n)
            total = scores[..., None] + logits.log_softmax(-1)  # (B, k, N)
            scores, flat = total.view(batch, k * n).topk(k, dim=-1)
            beam_index, piece = flat // n, flat % n
            chosen = torch.cat([chosen.gather(1, beam_index[..., None].expand(-1, -1, step)), piece[..., None]], 2)
            placed = placed.gather(1, beam_index[..., None].expand(-1, -1, n)).clone()
            placed.scatter_(2, piece[..., None], True)

        best = scores.argmax(-1)
        return chosen[torch.arange(batch), best], scores[torch.arange(batch), best]


# ------------------------------------------------------------------ helpers


def shift_right(slots: torch.Tensor) -> torch.Tensor:
    """(B, N) pieces per slot -> (B, N) previous piece per step; step 0 gets 0 (ignored, start vector)."""
    return F.pad(slots[:, :-1], (1, 0))


def placed_masks(targets: torch.Tensor) -> torch.Tensor:
    """(B, N, N) bool: [b, t, j] is True when piece j sits in a slot before t in the true order."""
    batch, n = targets.shape
    slot_of_piece = torch.empty_like(targets)
    slot_of_piece.scatter_(1, targets, torch.arange(n, device=targets.device).expand(batch, n))
    steps = torch.arange(n, device=targets.device)
    return slot_of_piece[:, None, :] < steps[None, :, None]


def neighbor_labels(targets: torch.Tensor, cols: int) -> torch.Tensor:
    """(B, N, N) long: for pieces A, B (shuffled indices), RIGHT if B is right of A, BELOW if below, else NONE."""
    batch, n = targets.shape
    slot = torch.empty_like(targets)
    slot.scatter_(1, targets, torch.arange(n, device=targets.device).expand(batch, n))
    row, col = slot // cols, slot % cols
    same_row = row[:, :, None] == row[:, None, :]
    right = same_row & (col[:, None, :] == col[:, :, None] + 1)
    below = (col[:, :, None] == col[:, None, :]) & (row[:, None, :] == row[:, :, None] + 1)
    labels = torch.full((batch, n, n), NONE, dtype=torch.long, device=targets.device)
    labels[right] = RIGHT
    labels[below] = BELOW
    return labels


def shuffle_puzzles(vectors: torch.Tensor, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """vectors: (B, N, D) in raster order. Returns shuffled (B, N, D) and targets (B, N), where targets[b, t]
    is the shuffled index of the piece that belongs in slot t."""
    batch, n, _ = vectors.shape
    perm = torch.stack([torch.randperm(n, generator=generator) for _ in range(batch)]).to(vectors.device)
    shuffled = vectors.gather(1, perm[..., None].expand(-1, -1, vectors.shape[-1]))  # shuffled[i] = raster[perm[i]]
    return shuffled, perm.argsort(dim=1)


def training_loss(
    model: PuzzleTransformer,
    pieces: torch.Tensor,
    targets: torch.Tensor,
    sampling_prob: float = 0.0,
    neighbor_weight: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """Pointer cross-entropy + neighbor_weight * neighbor cross-entropy. Returns (loss, logged numbers)."""
    pointer, neighbor = model.forward_train(pieces, targets, sampling_prob)
    pointer_loss = F.cross_entropy(pointer.flatten(0, 1), targets.flatten())

    labels = neighbor_labels(targets, model.config.cols)
    off_diagonal = ~torch.eye(labels.shape[1], dtype=torch.bool, device=labels.device)
    neighbor_loss = F.cross_entropy(neighbor[:, off_diagonal].flatten(0, 1), labels[:, off_diagonal].flatten())

    loss = pointer_loss + neighbor_weight * neighbor_loss
    with torch.no_grad():
        teacher_forced_acc = (pointer.argmax(-1) == targets).float().mean().item()
    return loss, {
        "loss": loss.item(),
        "pointer_loss": pointer_loss.item(),
        "neighbor_loss": neighbor_loss.item(),
        "teacher_forced_acc": teacher_forced_acc,
    }


def scheduled_sampling_prob(step: int, total_steps: int, start_frac: float = 0.25, max_prob: float = 0.5) -> float:
    """Probability of feeding the model's own pick: 0 until start_frac of training, then linear up to max_prob."""
    start = start_frac * total_steps
    if step < start or total_steps <= start:
        return 0.0
    return max_prob * min(1.0, (step - start) / (total_steps - start))


# ------------------------------------------------------------------ metrics


def puzzle_metrics(predicted: torch.Tensor, targets: torch.Tensor, rows: int, cols: int) -> dict:
    """predicted, targets: (B, N) piece index per slot. Returns batch means of:
    - direct: fraction of slots holding the right piece
    - neighbor: fraction of adjacent slot pairs (right and below) whose two pieces are true neighbors
      in that direction, wherever they sit
    - perfect: fraction of puzzles with every slot right
    """
    direct = (predicted == targets).float()
    labels = neighbor_labels(targets, cols)  # true relation between any two pieces
    grid = predicted.view(-1, rows, cols)
    batch = torch.arange(len(predicted), device=predicted.device)[:, None]
    right_ok = labels[batch, grid[:, :, :-1].flatten(1), grid[:, :, 1:].flatten(1)] == RIGHT
    below_ok = labels[batch, grid[:, :-1, :].flatten(1), grid[:, 1:, :].flatten(1)] == BELOW
    neighbor = torch.cat([right_ok, below_ok], dim=1).float()
    return {
        "direct": direct.mean().item(),
        "neighbor": neighbor.mean().item(),
        "perfect": direct.min(dim=1).values.mean().item(),
    }


def neighbor_head_accuracy(neighbor_logits: torch.Tensor, targets: torch.Tensor, cols: int) -> float:
    """For each true (A, right) and (A, below) pair: does the neighbor head rank the true B first among all
    other pieces? Top-1 accuracy over those pairs."""
    labels = neighbor_labels(targets, cols)
    n = labels.shape[1]
    hits, total = 0, 0
    for relation in (RIGHT, BELOW):
        scores = neighbor_logits[..., relation].masked_fill(torch.eye(n, dtype=torch.bool, device=labels.device), float("-inf"))
        has = (labels == relation).any(-1)  # (B, N) pieces that have a neighbor in this direction
        true_b = (labels == relation).float().argmax(-1)
        hits += ((scores.argmax(-1) == true_b) & has).sum().item()
        total += has.sum().item()
    return hits / max(total, 1)


# ------------------------------------------------------------------ checkpoints


def save_solver(model: PuzzleTransformer, path, **extra) -> None:
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save({"config": asdict(model.config), "state_dict": state_dict, **extra}, path)


def load_solver(path, device: str | torch.device = "cpu") -> PuzzleTransformer:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PuzzleTransformer(SolverConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
