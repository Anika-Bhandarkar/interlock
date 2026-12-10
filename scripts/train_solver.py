"""Train the puzzle solver transformer on frozen piece vectors (fixed grid, raster order).

    # real run: needs a trained edge embedder checkpoint
    uv run python scripts/train_solver.py --embedder ckpt/embedder_square.pt --out ckpt/solver.pt --epochs 30

    # pipeline check without an embedder checkpoint (random frozen embedder, so it learns little)
    uv run python scripts/train_solver.py --random-embedder --out ckpt/solver_test.pt --epochs 1 --limit 50

Puzzle format (grid, image and cell size, piece vector size) comes from interlock/puzzle_config.py.

Steps:
    1. Load the frozen embedder and cut + embed every train/val image once (cached under --cache-dir).
    2. Each step: shuffle each puzzle's pieces, then teacher forcing with scheduled sampling. The probability
       of feeding the model's own pick is 0 for the first --ss-start of training, then ramps linearly to
       --ss-max.
    3. Each epoch: val loss (teacher forced, no sampling) and greedy-decoded metrics (direct, neighbor,
       perfect). Best epoch by val greedy direct accuracy is saved to --out.
    4. End: val metrics with greedy (k = 1) and beam search (k = --beam) side by side, on the best checkpoint.
Resumable: the full training state is saved to <out>.last.pt after every epoch; re-run the same command to
continue after an interruption.
"""

import argparse
import json
from pathlib import Path

import torch

from interlock.data_collection.dataset import PROCESSED_DIR, load_manifest
from interlock.data_collection.piece_vector_dataset import load_or_build_cache
from interlock.models.edge_comparator import pick_device
from interlock.models.edge_embedder import EdgeEmbedder, load_embedder
from interlock.models.puzzle_transformer import SolverConfig, load_solver, shuffle_puzzles
from interlock.puzzle_config import GRID_COLS, GRID_ROWS
from interlock.models.solver_training import TrainSettings, evaluate, train

parser = argparse.ArgumentParser()
parser.add_argument("--embedder", help="EdgeEmbedder checkpoint (frozen)")
parser.add_argument("--random-embedder", action="store_true", help="untrained embedder, for pipeline checks only")
parser.add_argument("--out", required=True, help="where to save the best solver checkpoint")
parser.add_argument("--data-dir", default=str(PROCESSED_DIR))
parser.add_argument("--cache-dir", default="ckpt/vector_cache")
parser.add_argument("--jigsaw", action="store_true", help="cut with tabs; default is square pieces like the embedder")
parser.add_argument("--cuts-per-image", type=int, default=4, help="train puzzles per image (new seed + augmentation)")
parser.add_argument("--limit", type=int, default=None, help="use only the first N train and val images")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--weight-decay", type=float, default=0.01)
parser.add_argument("--neighbor-weight", type=float, default=0.5, help="lambda on the neighbor-head loss")
parser.add_argument("--ss-start", type=float, default=0.25, help="fraction of training before scheduled sampling starts")
parser.add_argument("--ss-max", type=float, default=0.5, help="final probability of feeding the model's own pick")
parser.add_argument("--beam", type=int, default=5)
parser.add_argument("--d-model", type=int, default=256)
parser.add_argument("--layers", type=int, default=4, help="encoder and decoder layers each")
parser.add_argument("--heads", type=int, default=8)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--device", default="auto")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
if not args.embedder and not args.random_embedder:
    parser.error("pass --embedder PATH, or --random-embedder for a pipeline check")

torch.manual_seed(args.seed)
device = pick_device(args.device)
square = not args.jigsaw

# ------------------------------------------------------------------ data (frozen embedder, cached vectors)

if args.random_embedder:
    embedder, embedder_name = EdgeEmbedder(), "random"
else:
    embedder, embedder_name = load_embedder(args.embedder, device), Path(args.embedder).stem
embedder = embedder.to(device).eval().requires_grad_(False)

train_rows = load_manifest("train", args.data_dir)[: args.limit]
val_rows = load_manifest("val", args.data_dir)[: args.limit]
tag = f"{embedder_name}_{GRID_ROWS}x{GRID_COLS}_{'square' if square else 'jigsaw'}_n{args.limit or 'all'}"
common = dict(embedder=embedder, square=square, processed_dir=args.data_dir)
train_cache = load_or_build_cache(
    Path(args.cache_dir) / f"train_{tag}_c{args.cuts_per_image}.pt",
    manifest_rows=train_rows, cuts_per_image=args.cuts_per_image, augment=True, **common,
)
val_cache = load_or_build_cache(
    Path(args.cache_dir) / f"val_{tag}.pt", manifest_rows=val_rows, cuts_per_image=1, augment=False, **common
)
train_vectors, val_vectors = train_cache["vectors"], val_cache["vectors"]

# fixed val shuffles so val numbers are comparable across epochs
val_pieces, val_targets = shuffle_puzzles(val_vectors.float(), torch.Generator().manual_seed(1234))

# ------------------------------------------------------------------ train (resumes from <out>.last.pt)

config = SolverConfig(  # rows, cols, input_dim: the standard format from interlock/puzzle_config.py
    d_model=args.d_model,
    num_heads=args.heads, encoder_layers=args.layers, decoder_layers=args.layers,
    ff_dim=4 * args.d_model, dropout=args.dropout,
)
settings = TrainSettings(
    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
    neighbor_weight=args.neighbor_weight, ss_start=args.ss_start, ss_max=args.ss_max, seed=args.seed,
)
out = Path(args.out)
print(f"device {device}, {len(train_vectors)} train / {len(val_vectors)} val puzzles of {config.num_pieces} pieces")
_, log = train(config, settings, train_vectors, val_pieces, val_targets,
               last_path=out.with_suffix(".last.pt"), best_path=out, device=device)

# ------------------------------------------------------------------ greedy vs beam on the best checkpoint

model = load_solver(out, device)
greedy = evaluate(model, val_pieces, val_targets, 1, args.batch_size, args.neighbor_weight)
beam = evaluate(model, val_pieces, val_targets, args.beam, args.batch_size, args.neighbor_weight)
print(f"best checkpoint, greedy: {json.dumps({k: round(v, 4) for k, v in greedy.items()})}")
print(f"best checkpoint, beam {args.beam}: {json.dumps({k: round(v, 4) for k, v in beam.items()})}")
out.with_suffix(".log.json").write_text(json.dumps({"log": log, "greedy": greedy, "beam": beam}, indent=1))
