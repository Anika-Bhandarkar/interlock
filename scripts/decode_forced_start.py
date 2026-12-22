"""How much of the solver's error comes from picking the wrong top-left piece? Decodes the val puzzles greedily
twice, once as usual and once with the true top-left piece forced into slot 0, and compares the two.

    uv run python scripts/decode_forced_start.py runs/solver/solver_square.pt \
        runs/solver/vector_cache/val_embedder_square_sa1b_10x10_square_nall.pt

Uses the same fixed val shuffle as train_solver.py (seed 1234), so normal greedy matches its logged numbers.
Prints, for both runs: direct / neighbor / perfect accuracy and where the first wrong slot falls; plus how often
the model's own slot 0 pick is right, and the rank of the true top-left piece among its slot 0 scores.

Then a sweep (--prefixes): the first k true pieces given, the rest greedy. direct_rest / neighbor_rest count only
the slots the model filled itself, so they don't rise just because more pieces were handed to it.
"""

import argparse
import json

import torch

from interlock.models.puzzle_transformer import (
    BELOW,
    RIGHT,
    PuzzleTransformer,
    load_solver,
    neighbor_labels,
    puzzle_metrics,
    shuffle_puzzles,
)


@torch.no_grad()
def greedy(model: PuzzleTransformer, pieces: torch.Tensor, forced: torch.Tensor | None = None):
    """Greedy decoding in raster order. forced: (B, F) pieces for the first F slots, taken as given.

    Returns (B, N) chosen piece per slot and (B, N) logits at slot 0.
    """
    batch, n, _ = pieces.shape
    memory = model.encode(pieces)
    chosen = torch.zeros(batch, 0, dtype=torch.long)
    placed = torch.zeros(batch, 1, n, dtype=torch.bool)
    first_logits = None
    for step in range(n):
        prev = torch.cat([torch.zeros(batch, 1, dtype=torch.long), chosen], dim=1)
        decoded = model.decode(memory, prev)[:, -1:]
        logits = model.pointer_logits(decoded, memory, placed)[:, 0]  # (B, N)
        if step == 0:
            first_logits = logits
        pick = forced[:, step] if forced is not None and step < forced.shape[1] else logits.argmax(-1)
        chosen = torch.cat([chosen, pick[:, None]], dim=1)
        placed[:, 0].scatter_(1, pick[:, None], True)
    return chosen, first_logits


def first_error(predicted: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """(B,) index of the first wrong slot; N when the puzzle is perfect."""
    wrong = predicted != targets
    return torch.where(wrong.any(1), wrong.float().argmax(1), torch.full_like(wrong[:, 0], wrong.shape[1], dtype=torch.long))


def summary(name: str, predicted: torch.Tensor, targets: torch.Tensor, rows: int, cols: int) -> dict:
    metrics = {k: round(v, 4) for k, v in puzzle_metrics(predicted, targets, rows, cols).items()}
    err = first_error(predicted, targets).float()
    metrics["first_error_median"] = err.median().item()
    metrics["first_error_mean"] = round(err.mean().item(), 1)
    print(f"{name:<22} " + "  ".join(f"{k} {v}" for k, v in metrics.items()))
    return metrics


def prefix_summary(k: int, predicted: torch.Tensor, targets: torch.Tensor, rows: int, cols: int) -> dict:
    """Metrics with the first k slots given. direct_rest and neighbor_rest count only what the model placed:
    slots >= k, and adjacent pairs with at least one slot >= k. perfect = every slot right."""
    n = rows * cols
    right = predicted == targets
    metrics = puzzle_metrics(predicted, targets, rows, cols)
    # neighbor accuracy per adjacent pair, restricted to pairs touching a model-placed slot
    labels = neighbor_labels(targets, cols)
    batch = torch.arange(len(predicted))[:, None]
    slots = torch.arange(n).view(rows, cols)
    pairs = [(slots[:, :-1].flatten(), slots[:, 1:].flatten(), RIGHT), (slots[:-1].flatten(), slots[1:].flatten(), BELOW)]
    hits, total = 0, 0
    for a, b, relation in pairs:
        keep = (a >= k) | (b >= k)
        ok = labels[batch, predicted[:, a[keep]], predicted[:, b[keep]]] == relation
        hits, total = hits + ok.sum().item(), total + ok.numel()
    run = (first_error(predicted, targets) - k).float()  # model-placed slots before its first mistake
    out = {
        "given": k,
        "direct_all": round(metrics["direct"], 4),
        "direct_rest": round(right[:, k:].float().mean().item(), 4) if k < n else 1.0,
        "neighbor_rest": round(hits / max(total, 1), 4),
        "perfect": round(metrics["perfect"], 4),
        "run_after_prefix_median": run.median().item(),
    }
    print("  ".join(f"{key} {value}" for key, value in out.items()))
    return out


parser = argparse.ArgumentParser()
parser.add_argument("solver", help="solver checkpoint (train_solver.py --out)")
parser.add_argument("val_cache", help="val piece vector cache (train_solver.py --cache-dir/val_*.pt)")
parser.add_argument("--batch-size", type=int, default=50)
parser.add_argument("--prefixes", default="0,1,3,5,7,10,20",
                    help="comma-separated k: decode greedily with the first k true pieces given")
parser.add_argument("--out", help="optional JSON file for the numbers")
args = parser.parse_args()

model = load_solver(args.solver, "cpu")
rows, cols = model.config.rows, model.config.cols
vectors = torch.load(args.val_cache, map_location="cpu", weights_only=False)["vectors"].float()
pieces, targets = shuffle_puzzles(vectors, torch.Generator().manual_seed(1234))  # same as train_solver.py
print(f"{len(pieces)} val puzzles of {rows}x{cols}")

normal, forced, first = [], [], []
for start in range(0, len(pieces), args.batch_size):
    p, t = pieces[start : start + args.batch_size], targets[start : start + args.batch_size]
    out, logits = greedy(model, p)
    normal.append(out)
    first.append(logits)
    forced.append(greedy(model, p, forced=t[:, :1])[0])
normal, forced, first = torch.cat(normal), torch.cat(forced), torch.cat(first)

# where does the true top-left piece rank among the model's slot 0 scores? (1 = its top pick)
true_score = first.gather(1, targets[:, :1])
rank = (first > true_score).sum(1) + 1
slot0 = {
    "slot0_acc": round((rank == 1).float().mean().item(), 4),
    "slot0_top5": round((rank <= 5).float().mean().item(), 4),
    "slot0_rank_median": rank.float().median().item(),
}
print("slot 0 (model's own pick): " + "  ".join(f"{k} {v}" for k, v in slot0.items()))

results = {"slot0": slot0, "greedy": summary("greedy", normal, targets, rows, cols),
           "greedy_true_top_left": summary("greedy, true top-left", forced, targets, rows, cols)}

# split normal greedy by whether slot 0 came out right on its own
right0 = normal[:, 0] == targets[:, 0]
for name, mask in (("  slot 0 right", right0), ("  slot 0 wrong", ~right0)):
    if mask.any():
        results[name.strip()] = summary(f"{name} (n={int(mask.sum())})", normal[mask], targets[mask], rows, cols)

print("\nfirst k true pieces given, the rest greedy:")
results["prefix_sweep"] = []
for k in (int(x) for x in args.prefixes.split(",")):
    decoded = torch.cat([greedy(model, pieces[s : s + args.batch_size], forced=targets[s : s + args.batch_size, :k])[0]
                         for s in range(0, len(pieces), args.batch_size)])
    results["prefix_sweep"].append(prefix_summary(k, decoded, targets, rows, cols))

if args.out:
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
