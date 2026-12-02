"""Minimal training loop for EdgeEmbedder (one puzzle per item, a few puzzles per optimizer step).

Trains on square pieces by default, so the model must use visual continuity; --jigsaw for tabbed pieces.
Runs on the Apple GPU (MPS) or CUDA when available, else CPU; --device cpu to force CPU.

    PYTHONPATH=. python scripts/train_embedder.py data/processed ckpt/embedder_square.pt 3
    PYTHONPATH=. python scripts/train_embedder.py data/processed ckpt/test.pt 1 --limit 40   # quick check
    PYTHONPATH=. python scripts/train_embedder.py data/processed ckpt/embedder_triplet.pt 3 --loss triplet
"""

import argparse
import json
import time

import torch
from torch.utils.data import DataLoader

from interlock.data_collection.dataset import load_manifest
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

parser = argparse.ArgumentParser()
parser.add_argument("data_dir")
parser.add_argument("out")
parser.add_argument("epochs", type=int)
parser.add_argument("--jigsaw", action="store_true", help="train on jigsaw pieces instead of squares")
parser.add_argument("--shape-mask", action="store_true", help="only score shape-compatible sides (jigsaw only)")
parser.add_argument("--limit", type=int, default=None, help="use only the first N training images")
parser.add_argument("--device", default="auto", help="auto (mps > cuda > cpu), mps, cuda or cpu")
parser.add_argument("--puzzles-per-step", type=int, default=4)
parser.add_argument("--loss", choices=("infonce", "triplet"), default="infonce")
parser.add_argument("--margin", type=float, default=0.2, help="triplet margin, on similarity in [-1, 1]")
parser.add_argument("--mining", choices=TRIPLET_MINING, default="semihard", help="triplet negative mining")
args = parser.parse_args()
if args.shape_mask and not args.jigsaw:
    parser.error("--shape-mask needs --jigsaw: square pieces have no tabs or blanks")

torch.manual_seed(0)
device = pick_device(args.device)
print(f"device: {device}, loss: {args.loss}" + (f" (margin {args.margin}, {args.mining})" if args.loss == "triplet" else ""), flush=True)

train = EdgeDataset(load_manifest("train", args.data_dir)[: args.limit], processed_dir=args.data_dir,
                    square=not args.jigsaw)
model = EdgeEmbedder().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
steps_per_epoch = -(-len(train) // args.puzzles_per_step)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.epochs * steps_per_epoch)
print(f"{len(train)} puzzles, {steps_per_epoch} steps per epoch, {args.epochs} epochs", flush=True)

log = []
for epoch in range(args.epochs):
    train.set_epoch(epoch)
    loader = DataLoader(train, batch_size=args.puzzles_per_step, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(epoch))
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
    log.append(entry)
    print(json.dumps(entry), flush=True)
    save_embedder(model, args.out, log=json.dumps(log))