"""GRPO-style RL on jigsaw puzzles with Tinker (LoRA), on a configurable mix of grid sizes.

Each step samples --groups-per-batch puzzles from the size mix, rolls each out --group-size times in the puzzle env
(rl/env.py: place / remove / finish tools, reward = final-board score), and takes one LoRA update with rewards
centered per group. Groups where every rollout scores the same carry no signal and are dropped.

    # dry run: mix counts, first batches, prompt tokens per size; no Tinker calls, free
    uv run python scripts/train_rl.py --name r1-small --sizes 3,4,5 --freqs 1,2,2 --dry-run

    # round 1: small puzzles
    uv run modal run --detach rl/infra/modal_job.py scripts/train_rl.py \\
        --name r1-small --sizes 3,4,5 --freqs 1,2,2 --steps 100

    # round 2: bigger puzzles, starting from round 1's final weights
    uv run modal run --detach rl/infra/modal_job.py scripts/train_rl.py \\
        --name r2-mid --sizes 4-8 --freqs 1,2,2,2,1 --init-from r1-small

Size mix: --sizes takes sides in order, with ranges ("3,4,5" or "3-5" or "3-5,8"); --freqs gives one relative weight
per side in the same order (any positive numbers; normalized; default uniform). The mix is exact over the run.

Outputs go to runs_dir()/rl/<name>/: interlock_config.json (this script's settings), the cookbook's config.json, metrics.jsonl (reward and env metrics, overall and
per size as size_NN/...), checkpoints.jsonl (tinker:// paths), sampled rollouts. Re-running the same command resumes
from the last checkpoint; a changed config needs a new --name. --init-from takes a run name (its last checkpoint) or
a tinker:// state path and starts fresh optimizer state from those weights.

In-training eval (--eval-every) runs the val puzzles scripts/eval_baseline.py uses (--eval-sizes, default 3,9,15, 5
each, 1 sample), so its numbers compare directly with the baseline runs. For a fuller eval of a checkpoint, run
scripts/eval_baseline.py --model-path <sampler_path from checkpoints.jsonl>.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl.infra.config import BASE_MODEL, key_fingerprint, load_env, runs_dir  # noqa: E402

load_env()

# settings that may differ when re-running an existing --name (resume); anything else needs a new name
MAY_CHANGE_ON_RESUME = {"name", "eval_every", "save_every", "dry_run", "wandb_project", "stream_minibatches"}


def parse_side_list(spec: str) -> list[int]:
    """'3,4,5' or '3-5' or '3-5,8' -> sides in the order given (ranges expanded). '' -> []."""
    out: list[int] = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    if len(set(out)) != len(out):
        raise SystemExit(f"duplicate sides in {spec!r}")
    if out and min(out) < 2:
        raise SystemExit(f"sides must be >= 2 in {spec!r}")
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: outputs go to runs_dir()/rl/<name>")
    # data
    ap.add_argument("--sizes", required=True, help="grid sides in order, e.g. 3,4,5 or 3-5")
    ap.add_argument("--freqs", help="relative frequency per side, same order as --sizes, e.g. 1,2,2 (default uniform)")
    ap.add_argument("--steps", type=int, default=100, help="training steps (batches)")
    ap.add_argument("--groups-per-batch", type=int, default=64, help="puzzles per step (64 x 8 = 512 rollouts, as Jigsaw-R1)")
    ap.add_argument("--group-size", type=int, default=8, help="rollouts per puzzle (GRPO group)")
    ap.add_argument("--seed", type=int, default=0, help="picks images, cuts and the size order")
    # model
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--renderer", help="override the recommended renderer, e.g. qwen3_5_disable_thinking")
    ap.add_argument("--init-from", help="run name (uses its last checkpoint) or tinker:// state path to start from")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5,
                    help="LoRA learning rate: ~10x the 1e-6 full fine-tuning rate of the jigsaw RL papers")
    ap.add_argument("--loss-fn", help="cookbook loss (default importance_sampling; stable_reinforce with --async-steps-ahead)")
    ap.add_argument("--temperature", type=float, default=1.0)
    # env
    ap.add_argument("--max-tokens", type=int, default=8192, help="generated tokens per turn")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--context-window", type=int, default=65536)
    ap.add_argument("--w-direct", type=float, default=0.5, help="reward = w*direct + (1-w)*neighbors")
    # overlapping sampling and training (both off = fully synchronous)
    ap.add_argument("--stream-minibatches", type=int, default=0,
                    help="split each step into N minibatches and train on each as soon as its groups finish, while the "
                         "rest are still sampling; stays on-policy. N must divide --groups-per-batch (0 = off)")
    ap.add_argument("--async-steps-ahead", type=int,
                    help="let sampling run up to K steps ahead of training (off-policy by up to K updates; 0 = async "
                         "machinery but on-policy). Best for thinking runs, where rollout lengths vary a lot")
    # eval / checkpoints / logging
    ap.add_argument("--eval-sizes", default="3,9,15", help="val grid sides for in-training eval ('' = none)")
    ap.add_argument("--eval-puzzles-per-size", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=10, help="steps between evals (0 = never)")
    ap.add_argument("--save-every", type=int, default=10, help="steps between checkpoints (the last is always saved)")
    ap.add_argument("--wandb-project", help="log to W&B too (needs WANDB_API_KEY)")
    ap.add_argument("--dry-run", action="store_true", help="build the dataset and count prompt tokens; no Tinker")
    return ap


# ---------------------------------------------------------------- config

def resolve_init(spec: str | None) -> str | None:
    """Run name or tinker:// path -> tinker:// state path (None passes through)."""
    if spec is None or spec.startswith("tinker://"):
        return spec
    from tinker_cookbook.checkpoint_utils import get_last_checkpoint

    run_dir = runs_dir() / "rl" / spec
    record = get_last_checkpoint(str(run_dir)) if run_dir.exists() else None
    if record is None or not record.state_path:
        raise SystemExit(f"--init-from {spec!r}: no checkpoint in {run_dir}/checkpoints.jsonl (a run trained on "
                         f"Modal needs `modal run rl/infra/modal_job.py --pull rl/{spec}` to read it locally)")
    print(f"init from {spec} step {record.batch}: {record.state_path}")
    return record.state_path


def run_config(args) -> dict:
    """Everything that defines the run, as saved to config.json."""
    from tinker_cookbook.model_info import get_recommended_renderer_name

    from rl.dataset import normalize_mix

    try:
        sizes, weights = normalize_mix(parse_side_list(args.sizes),
                                       [float(f) for f in args.freqs.split(",")] if args.freqs else None)
    except ValueError as e:
        raise SystemExit(f"--sizes/--freqs: {e}") from None
    cfg = {k: v for k, v in vars(args).items()}
    cfg.update(
        sizes=list(sizes),
        freqs=[round(w, 6) for w in weights],
        eval_sizes=parse_side_list(args.eval_sizes),
        renderer=args.renderer or get_recommended_renderer_name(args.model),
        init_from=args.init_from,
        loss_fn=args.loss_fn or ("stable_reinforce" if args.async_steps_ahead is not None else "importance_sampling"),
    )
    if cfg["stream_minibatches"] < 0 or (cfg["async_steps_ahead"] is not None and cfg["async_steps_ahead"] < 0):
        raise SystemExit("--stream-minibatches and --async-steps-ahead must be >= 0")
    if cfg["stream_minibatches"] and cfg["groups_per_batch"] % cfg["stream_minibatches"]:
        raise SystemExit(f"--stream-minibatches {cfg['stream_minibatches']} must divide "
                         f"--groups-per-batch {cfg['groups_per_batch']}")
    return cfg


def check_or_write_config(out_dir: Path, cfg: dict) -> None:
    path = out_dir / "interlock_config.json"  # the cookbook writes its own config.json in the same folder
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: (old.get(k), cfg.get(k)) for k in set(old) | set(cfg)
                if k not in MAY_CHANGE_ON_RESUME and old.get(k) != cfg.get(k)}
        if diff:
            raise SystemExit(f"{out_dir} has a different config; use a new --name. Differences (old, new): {diff}")
        print(f"resuming {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: v for k, v in cfg.items() if k != "dry_run"}, indent=2))


def make_builder(cfg: dict):
    from rl.dataset import PuzzleDatasetBuilder

    return PuzzleDatasetBuilder(
        model_name=cfg["model"], renderer_name=cfg["renderer"],
        sizes=tuple(cfg["sizes"]), freqs=tuple(cfg["freqs"]),
        steps=cfg["steps"], groups_per_batch=cfg["groups_per_batch"], group_size=cfg["group_size"],
        seed=cfg["seed"], max_turns=cfg["max_turns"], max_generation_tokens=cfg["max_tokens"],
        context_window=cfg["context_window"], w_direct=cfg["w_direct"],
        eval_sizes=tuple(cfg["eval_sizes"]), eval_puzzles_per_size=cfg["eval_puzzles_per_size"],
    )


# ---------------------------------------------------------------- dry run

async def dry_run(cfg: dict) -> None:
    from rl.dataset import _renderer
    from rl.env import build_puzzle_env

    builder = make_builder(cfg)
    train = builder.train_builders()
    evals = builder.eval_builders()
    gpb = cfg["groups_per_batch"]
    counts = Counter(b.n for b in train)
    print(f"model {cfg['model']}  renderer {cfg['renderer']}  lr {cfg['lr']:.2e}  lora rank {cfg['lora_rank']}  "
          f"loss {cfg['loss_fn']}")
    mode = ("async, sampling up to %d steps ahead" % cfg["async_steps_ahead"]
            if cfg["async_steps_ahead"] is not None else "synchronous")
    if cfg["stream_minibatches"]:
        mode += f", streaming {cfg['stream_minibatches']} minibatches per step"
    print(f"mode: {mode}")
    print(f"{cfg['steps']} steps x {gpb} puzzles x {cfg['group_size']} rollouts = "
          f"{len(train) * cfg['group_size']} rollouts; {len(set(b.image_rel for b in train))} distinct train images")
    print("first batches:", " | ".join(
        " ".join(str(b.n) for b in train[i * gpb:(i + 1) * gpb]) for i in range(min(3, cfg["steps"]))))

    renderer = _renderer(cfg["model"], cfg["renderer"])
    print(f"\n{'n':>3} {'pieces':>6} {'freq':>6} {'groups':>6} {'prompt_tok':>10}")
    for n, w in zip(cfg["sizes"], cfg["freqs"]):
        b = next(b for b in train if b.n == n) if counts[n] else None
        tok = build_puzzle_env(b.task(), renderer, builder.env_settings())[0] if b else None
        tok_len = tok.renderer.build_generation_prompt(tok.message_env.initial_messages).length if tok else 0
        print(f"{n:>3} {n * n:>6} {w:>6.3f} {counts[n]:>6} {tok_len:>10}")
    prompt_per_step = 0
    # first-turn prompt tokens summed over one step's rollouts: a floor on prefill per step (later turns add more)
    for b in train[:gpb]:
        env = build_puzzle_env(b.task(), renderer, builder.env_settings())[0]
        prompt_per_step += env.renderer.build_generation_prompt(env.message_env.initial_messages).length
    print(f"\nstep 0 first-turn prompt tokens: {prompt_per_step * cfg['group_size']:,} "
          f"({gpb} puzzles x {cfg['group_size']} rollouts); later turns and generation add to this")
    if evals:
        print(f"eval every {cfg['eval_every']} steps: {len(evals)} val puzzles, sizes {cfg['eval_sizes']}")


# ---------------------------------------------------------------- main

def build_train_config(cfg: dict, out_dir: Path, init_path: str | None):
    from tinker_cookbook.rl import train

    async_cfg = stream_cfg = None
    if cfg["async_steps_ahead"] is not None:
        # async runs take the loss from AsyncConfig; Config.loss_fn stays at its default
        async_cfg = train.AsyncConfig(groups_per_batch=cfg["groups_per_batch"],
                                      sampling_steps_ahead=cfg["async_steps_ahead"], loss_fn=cfg["loss_fn"])
    if cfg["stream_minibatches"]:
        stream_cfg = train.StreamMinibatchConfig(groups_per_batch=cfg["groups_per_batch"],
                                                 num_minibatches=cfg["stream_minibatches"])
    return train.Config(
        learning_rate=cfg["lr"],
        dataset_builder=make_builder(cfg),
        model_name=cfg["model"],
        recipe_name="interlock_puzzle_rl",
        renderer_name=cfg["renderer"],
        max_tokens=cfg["max_tokens"],
        temperature=cfg["temperature"],
        log_path=str(out_dir),
        lora_rank=cfg["lora_rank"],
        loss_fn="importance_sampling" if async_cfg else cfg["loss_fn"],
        async_config=async_cfg,
        stream_minibatch_config=stream_cfg,
        load_checkpoint_path=init_path,
        eval_every=cfg["eval_every"],
        save_every=cfg["save_every"],
        remove_constant_reward_groups=True,  # all-equal groups have zero advantage: no signal, skip the compute
        catch_group_errors=True,             # one failed puzzle skips its group, not the whole run
        wandb_project=cfg["wandb_project"],
        wandb_name=cfg["name"] if cfg["wandb_project"] else None,
        session_name=f"interlock-{cfg['name']}",
        max_steps=cfg["steps"],
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = run_config(args)
    out_dir = runs_dir() / "rl" / args.name

    if args.dry_run:
        asyncio.run(dry_run(cfg))
        return

    check_or_write_config(out_dir, cfg)
    config = build_train_config(cfg, out_dir, resolve_init(cfg["init_from"]))
    print(f"training {args.name}: {cfg['sizes']} @ {cfg['freqs']}, {cfg['steps']} steps "
          f"(Tinker key ...{key_fingerprint()}) -> {out_dir}")
    from tinker_cookbook.rl import train

    asyncio.run(train.main(config))


if __name__ == "__main__":
    main()
