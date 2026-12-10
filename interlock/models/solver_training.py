"""Training loop for the puzzle solver transformer, shared by scripts/train_solver.py and the Colab notebook.

Resumable: after every epoch the full state (model, optimizer, LR schedule, step, log, best score, RNG) is
written to `last_path`. Calling train() again with the same last_path picks up at the next epoch, which is
what you want after a Colab disconnect. The best epoch by val greedy direct accuracy goes to `best_path`.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from interlock.models.puzzle_transformer import (
    PuzzleTransformer,
    SolverConfig,
    neighbor_head_accuracy,
    puzzle_metrics,
    save_solver,
    scheduled_sampling_prob,
    shuffle_puzzles,
    training_loss,
)


@dataclass
class TrainSettings:
    epochs: int = 30
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    neighbor_weight: float = 0.5  # lambda on the neighbor-head loss
    ss_start: float = 0.25  # fraction of training before scheduled sampling starts
    ss_max: float = 0.5  # final probability of feeding the model's own pick
    seed: int = 0


@torch.no_grad()
def evaluate(model: PuzzleTransformer, pieces: torch.Tensor, targets: torch.Tensor, beam_size: int = 1,
             batch_size: int = 32, neighbor_weight: float = 0.5) -> dict:
    """Val metrics: teacher-forced loss and accuracy, neighbor-head top-1, and decoded direct / neighbor / perfect."""
    device = next(model.parameters()).device
    rows, cols = model.config.rows, model.config.cols
    was_training = model.training
    model.eval()
    totals, count = {}, 0
    for start in range(0, len(pieces), batch_size):
        batch_pieces = pieces[start : start + batch_size].to(device)
        batch_targets = targets[start : start + batch_size].to(device)
        _, logged = training_loss(model, batch_pieces, batch_targets, 0.0, neighbor_weight)
        predicted, _ = model.beam_search(batch_pieces, beam_size)
        numbers = {
            "val_loss": logged["loss"],
            "val_tf_acc": logged["teacher_forced_acc"],
            "neighbor_head_acc": neighbor_head_accuracy(model.neighbor_logits(model.encode(batch_pieces)), batch_targets, cols),
            **puzzle_metrics(predicted, batch_targets, rows, cols),
        }
        for key, value in numbers.items():
            totals[key] = totals.get(key, 0.0) + value * len(batch_pieces)
        count += len(batch_pieces)
    model.train(was_training)
    return {key: value / count for key, value in totals.items()}


def train(
    config: SolverConfig,
    settings: TrainSettings,
    train_vectors: torch.Tensor,
    val_pieces: torch.Tensor,
    val_targets: torch.Tensor,
    last_path: Path,
    best_path: Path,
    device: torch.device | str = "cpu",
) -> tuple[PuzzleTransformer, list[dict]]:
    """Train (or resume) the solver. train_vectors: (M, N, D) raster order, shuffled every step.

    Returns the model at the end of training and the per-epoch log.
    """
    last_path, best_path = Path(last_path), Path(best_path)
    torch.manual_seed(settings.seed)
    model = PuzzleTransformer(config).to(device)
    steps_per_epoch = -(-len(train_vectors) // settings.batch_size)
    total_steps = settings.epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=settings.lr, total_steps=total_steps, pct_start=0.05)
    log, best, step, first_epoch = [], -1.0, 0, 0

    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["config"] != asdict(config) or state["settings"] != asdict(settings):
            raise ValueError(f"{last_path} was saved with different settings; delete it or use another path")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["rng"])
        log, best, step, first_epoch = state["log"], state["best"], state["step"], state["epoch"] + 1
        print(f"resumed from {last_path} at epoch {first_epoch} (step {step})", flush=True)

    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, {len(train_vectors)} train puzzles, "
          f"{steps_per_epoch} steps/epoch, {total_steps} steps", flush=True)

    p = 0.0
    for epoch in range(first_epoch, settings.epochs):
        model.train()
        started, running = time.time(), {}
        order = torch.randperm(len(train_vectors))
        for start in range(0, len(order), settings.batch_size):
            pieces, targets = shuffle_puzzles(train_vectors[order[start : start + settings.batch_size]].float())
            p = scheduled_sampling_prob(step, total_steps, settings.ss_start, settings.ss_max)
            loss, logged = training_loss(model, pieces.to(device), targets.to(device), p, settings.neighbor_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            for key, value in logged.items():
                running[key] = running.get(key, 0.0) + value

        val = evaluate(model, val_pieces, val_targets, 1, settings.batch_size, settings.neighbor_weight)
        entry = {"epoch": epoch, "sampling_prob": round(p, 3), "seconds": round(time.time() - started, 1),
                 **{key: value / steps_per_epoch for key, value in running.items()}, **val}
        log.append(entry)
        print(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in entry.items()), flush=True)

        if val["direct"] > best:
            best = val["direct"]
            best_path.parent.mkdir(parents=True, exist_ok=True)
            save_solver(model, best_path, epoch=epoch, val=json.dumps(val))
        last_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = last_path.with_suffix(".tmp")
        torch.save({"config": asdict(config), "settings": asdict(settings), "model": model.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": torch.get_rng_state(),
                    "log": log, "best": best, "step": step, "epoch": epoch}, tmp)
        tmp.replace(last_path)  # write then rename, so a disconnect mid-save can't corrupt the last good state

    return model, log
