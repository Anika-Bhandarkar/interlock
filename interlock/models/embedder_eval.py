"""Neighbor-retrieval metrics for a trained EdgeEmbedder, shared by scripts/train_embedder.py (val metrics
every epoch) and scripts/evaluate_embedder.py (full report).

For every true seam (right and below) in a shuffled val puzzle, rank the true neighbor among all candidate
pieces by embedder score. top1 = share ranked first, top5 = share in the first 5, mrr = mean of 1 / rank.
Ties count against the true neighbor (edge_comparator.neighbor_ranks), so a model that scores everything
the same can't look good.
"""

import numpy as np
import torch

from interlock.models.edge_comparator import neighbor_ranks
from interlock.models.edge_embedder import EdgeEmbedder, edge_strips, embedding_score_matrix


def check_input_shape(model: EdgeEmbedder, pieces: np.ndarray, masks: np.ndarray) -> None:
    """Raise a clear error if this puzzle's strips don't have the shape the embedder was built for.

    The embedder flattens its feature map into a linear layer, so it only takes one cell size.
    """
    strip_shape = tuple(edge_strips(pieces[:1], masks[:1]).shape[-2:])
    expected = tuple(model.config["input_shape"])
    if strip_shape != expected:
        raise ValueError(
            f"puzzle strips are {strip_shape} but the embedder expects {expected}. The cell size is wrong: "
            f"check the image size and grid (see interlock/puzzle_config.py), or retrain the embedder. "
            f"Checkpoints from before commit 1c5e82a expect (72, 40) and must be retrained."
        )


def summarize_ranks(ranks: np.ndarray) -> dict[str, float]:
    """top1, top5, mrr and mean_rank of an array of ranks (1 = best)."""
    ranks = np.asarray(ranks, dtype=np.float64)
    if ranks.size == 0:
        return {"top1": float("nan"), "top5": float("nan"), "mrr": float("nan"), "mean_rank": float("nan")}
    return {"top1": float(np.mean(ranks == 1)), "top5": float(np.mean(ranks <= 5)),
            "mrr": float(np.mean(1 / ranks)), "mean_rank": float(ranks.mean())}


def puzzle_ranks(logits: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Ranks of the true neighbor for every right and below seam of one puzzle."""
    return np.concatenate(list(neighbor_ranks(logits, positions).values()))


@torch.no_grad()
def retrieval_metrics(model: EdgeEmbedder, puzzles, num_puzzles: int | None = None, shape_mask: bool = False,
                      seed: int = 0) -> dict[str, float]:
    """top1 / top5 / mrr / mean_rank over the first num_puzzles of a PuzzleDataset, pieces shuffled.

    shape_mask=False for square pieces (every side is FLAT, so a shape mask would rule out everything).
    Puts the model in eval mode; call model.train() afterwards if you are still training.
    """
    model.eval()
    count = len(puzzles) if num_puzzles is None else min(num_puzzles, len(puzzles))
    rng = np.random.default_rng(seed)
    ranks = []
    for index in range(count):
        pieces, masks, positions = puzzles[index]
        if index == 0:
            check_input_shape(model, pieces, masks)
        order = rng.permutation(len(pieces))
        pieces, masks, positions = pieces[order], masks[order], positions[order]
        logits = embedding_score_matrix(model, pieces, masks, shape_mask=shape_mask)
        ranks.append(puzzle_ranks(logits, positions))
    metrics = summarize_ranks(np.concatenate(ranks) if ranks else np.array([]))
    metrics["puzzles"] = count
    return metrics
