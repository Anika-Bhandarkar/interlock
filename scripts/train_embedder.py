"""Train EdgeEmbedder (one puzzle per item, a few puzzles per optimizer step).

Trains on square pieces by default, so the model must use visual continuity; --jigsaw for tabbed pieces.
Runs on the Apple GPU (MPS) or CUDA when available, else CPU; --device cpu to force CPU.

After every epoch it scores --val-puzzles val puzzles (neighbor retrieval, see interlock/models/embedder_eval.py)
and writes two checkpoints:
    OUT              the epoch with the best val top-1 (this is the one to freeze for the solver)
    OUT_last.pt      the latest epoch
Both hold the per-epoch log (train loss / acc, val top1 / top5 / mrr), which evaluate_embedder.py plots.

    PYTHONPATH=. python scripts/train_embedder.py data/processed ckpt/embedder_square.pt 10
    PYTHONPATH=. python scripts/train_embedder.py data/processed ckpt/test.pt 1 --limit 40 --val-puzzles 5   # quick check
    PYTHONPATH=. python scripts/train_embedder.py data/processed ckpt/embedder_infonce.pt 10 --loss infonce

Then evaluate:
    PYTHONPATH=. python scripts/evaluate_embedder.py ckpt/embedder_square.pt --data data/processed --square
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from interlock.data_collection.dataset import PuzzleDataset, load_manifest
from interlock.data_collection.edge_dataset import EdgeDataset
from interlock.models.edge_comparator import pick_device
from interlock.models.edge_embedder import (
    TRIPLET_MINING,
    EdgeEmbedder,
    contrastive_loss,
    save_embedder,
    shape_candidates,
    triplet_loss,
)
from interlock.models.embedder_eval import check_input_shape, retrieval_metrics
from interlock.puzzle_config import CELL_SIZE, IMAGE_SIZE


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", help="processed data folder (manifest.csv plus train/ and val/)")
    parser.add_argument("out", help="checkpoint path for the best epoch, e.g. ckpt/embedder_square.pt")
    parser.add_argument("epochs", type=int)
    parser.add_argument("--jigsaw", action="store_true", help="train on jigsaw pieces instead of squares")
    parser.add_argument("--shape-mask", action="store_true", help="only score shape-compatible sides (jigsaw only)")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training images")
    parser.add_argument("--val-puzzles", type=int, default=50, help="val puzzles scored after each epoch; 0 = skip")
    parser.add_argument("--device", default="auto", help="auto (mps > cuda > cpu), mps, cuda or cpu")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (2 is a good value on Colab)")
    parser.add_argument("--puzzles-per-step", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3, help="peak learning rate of the OneCycle schedule")
    parser.add_argument("--loss", choices=("infonce", "triplet"), default="triplet")
    parser.add_argument("--margin", type=float, default=0.2, help="triplet margin, on similarity in [-1, 1]")
    parser.add_argument("--mining", choices=TRIPLET_MINING, default="semihard", help="triplet negative mining")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.shape_mask and not args.jigsaw:
        parser.error("--shape-mask needs --jigsaw: square pieces have no tabs or blanks")
    return args


def last_path(out: Path) -> Path:
    return out.with_name(f"{out.stem}_last{out.suffix}")


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    print(f"device: {device}, loss: {args.loss}"
          + (f" (margin {args.margin}, {args.mining})" if args.loss == "triplet" else ""), flush=True)

    square = not args.jigsaw
    train_rows = load_manifest("train", args.data_dir)[: args.limit]
    val_rows = load_manifest("val", args.data_dir)
    if not train_rows:
        raise SystemExit(f"no train rows in {args.data_dir}/manifest.csv")
    train = EdgeDataset(train_rows, processed_dir=args.data_dir, square=square, seed=args.seed)
    val = PuzzleDataset(val_rows, args.data_dir, square=square) if args.val_puzzles > 0 and val_rows else None

    model = EdgeEmbedder().to(device)
    # fail before training if the data doesn't give the cell size the embedder is built for
    first_strips = train[0][0]
    if tuple(first_strips.shape[-2:]) != tuple(model.config["input_shape"]):
        raise SystemExit(f"training strips are {tuple(first_strips.shape[-2:])}, embedder expects "
                         f"{model.config['input_shape']}: images must be {IMAGE_SIZE} px for {CELL_SIZE} px cells "
                         f"(see interlock/puzzle_config.py and scripts/preprocess.py)")
    if val is not None:
        check_input_shape(model, *val[0][:2])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr / 2, weight_decay=1e-4)
    steps_per_epoch = -(-len(train) // args.puzzles_per_step)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    print(f"{len(train)} train puzzles, {steps_per_epoch} steps per epoch, {args.epochs} epochs, "
          f"{min(args.val_puzzles, len(val)) if val else 0} val puzzles per epoch", flush=True)

    log, best = [], -1.0
    for epoch in range(args.epochs):
        train.set_epoch(epoch)
        loader = DataLoader(train, batch_size=args.puzzles_per_step, shuffle=True, num_workers=args.workers,
                            generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
        model.train()
        t0, tot_loss, tot_acc, n = time.time(), 0.0, 0.0, 0
        for strips, partners, types in loader:
            strips, partners = strips.to(device), partners.to(device)
            # one forward over all puzzles in the step, loss per puzzle (negatives = same puzzle only)
            emb = model(strips.flatten(0, 1)).view(*strips.shape[:2], -1)
            losses, accs = [], []
            for k in range(len(strips)):
                mask = None
                if args.shape_mask:
                    mask = torch.from_numpy(shape_candidates(types[k].numpy())).to(device)
                if args.loss == "triplet":
                    loss, acc = triplet_loss(model, emb[k], partners[k], args.margin, args.mining, mask)
                else:
                    loss, acc = contrastive_loss(model, emb[k], partners[k], mask)
                losses.append(loss), accs.append(acc)
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item()
            tot_acc += torch.stack(accs).mean().item()
            n += 1
            if n % 25 == 0:  # progress inside the epoch, so a long epoch doesn't look frozen
                print(f"  epoch {epoch} step {n}/{steps_per_epoch}  loss {tot_loss / n:.3f}  acc {tot_acc / n:.3f}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)

        entry = {"epoch": epoch, "loss": round(tot_loss / n, 4), "acc": round(tot_acc / n, 4),
                 "temperature": round(1 / model.scale.item(), 4), "sec": round(time.time() - t0)}
        if val is not None:
            metrics = retrieval_metrics(model, val, args.val_puzzles, shape_mask=args.shape_mask)
            entry.update({f"val_{k}": round(metrics[k], 4) for k in ("top1", "top5", "mrr")})
        log.append(entry)
        print(json.dumps(entry), flush=True)

        extra = dict(log=json.dumps(log), loss_name=args.loss, square=square)
        save_embedder(model, last_path(out), **extra)
        score = entry.get("val_top1", epoch)  # no val: the latest epoch counts as best
        if score > best:
            best = score
            shutil.copyfile(last_path(out), out)
            print(f"  saved {out} (best so far)", flush=True)
    return log


if __name__ == "__main__":
    main()
