"""Inference-only puzzle eval: how much of each puzzle a model completes, for grids from 2 x 2 to 15 x 15.

Each rollout is one episode of the RL environment (rl/env.py): the model sees every piece as an image, places them
with tool calls, and the final board is scored. No training. Same env and settings as RL will use.

    uv run python scripts/eval_baseline.py --name base-9b --dry-run           # tasks, prompt tokens per size; free
    uv run python scripts/eval_baseline.py --name base-9b                     # 2..15, 5 puzzles per size, 1 sample
    uv run python scripts/eval_baseline.py --name base-9b --sizes 2-6 --puzzles-per-size 10 --samples 2
    uv run python scripts/eval_baseline.py --summarize runs/eval/base-9b
    uv run modal run --detach rl/infra/modal_job.py scripts/eval_baseline.py --name base-9b   # on Modal

Puzzles: val images from data/processed (or --image files, for testing), puzzle i of every size uses image i and
seed i, so sizes are comparable. Outputs go to runs_dir()/eval/<name>/: config.json, results.jsonl (one line per
rollout, with the transcript), summary.json. Re-running the same command resumes; a different config needs a new
--name.

Metrics per grid size: direct (share of cells right), neighbors (share of adjacent pairs right), perfect (whole
puzzle right), finished (called finish()), placed (share of cells filled), noops (invalid moves, which change nothing), and a random-placement baseline on the
same puzzles.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl.infra.config import BASE_MODEL, key_fingerprint, load_env, runs_dir  # noqa: E402

load_env()

MAY_CHANGE_ON_RESUME = {"concurrency", "name"}


def parse_sizes(spec: str) -> list[int]:
    """'2-15' or '2,3,5' or '2-4,8' -> sorted list of grid sides."""
    out: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    if not out or min(out) < 2:
        raise SystemExit(f"bad --sizes {spec!r}: need sides >= 2")
    return sorted(out)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="run name: outputs go to runs_dir()/eval/<name>")
    ap.add_argument("--summarize", type=Path, help="print the summary of an existing run folder and exit")
    ap.add_argument("--sizes", default="2-15", help="grid sides, e.g. 2-15 or 2,3,5")
    ap.add_argument("--puzzles-per-size", type=int, default=5)
    ap.add_argument("--samples", type=int, default=1, help="rollouts per puzzle")
    ap.add_argument("--split", default="val")
    ap.add_argument("--image", type=Path, action="append",
                    help="use these image files instead of the processed split (repeatable; for testing)")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--model-path", help="tinker://... sampler weights to evaluate instead of the base model")
    ap.add_argument("--renderer", help="override the recommended renderer, e.g. qwen3_5_disable_thinking")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=8192, help="per turn")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--context-window", type=int, help="default: the model's Tinker limit")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="build tasks and count prompt tokens; no sampling")
    return ap


# ---------------------------------------------------------------- tasks


def load_images(args) -> list[tuple[str, np.ndarray]]:
    if args.image:
        from PIL import Image

        return [(p.stem, np.asarray(Image.open(p).convert("RGB"))) for p in args.image]
    from rl.puzzle import load_split_images

    return load_split_images(args.split, limit=args.puzzles_per_size)


def build_tasks(args) -> list:
    from rl.puzzle import make_task

    images = load_images(args)
    tasks = []
    for n in parse_sizes(args.sizes):
        for i in range(args.puzzles_per_size):
            image_id, image = images[i % len(images)]
            tasks.append(make_task(image, n, seed=i, image_id=image_id))
    return tasks


def make_renderer(args):
    from tinker_cookbook import renderers
    from tinker_cookbook.image_processing_utils import get_image_processor
    from tinker_cookbook.model_info import get_recommended_renderer_name
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    name = args.renderer or get_recommended_renderer_name(args.model)
    renderer = renderers.get_renderer(name, get_tokenizer(args.model), image_processor=get_image_processor(args.model),
                                      model_name=args.model)
    return renderer, name


# ---------------------------------------------------------------- records


def _content_to_json(content) -> str | list:
    if isinstance(content, str):
        return content
    out = []
    for p in content:
        if p["type"] == "image":
            img = p["image"]
            out.append({"type": "image", "size": list(img.size) if hasattr(img, "size") else str(img)[:80]})
        else:
            out.append({k: v for k, v in p.items()})
    return out


def _msg_to_json(m: dict) -> dict:
    d = {"role": m["role"], "content": _content_to_json(m.get("content", ""))}
    for k in ("tool_calls", "unparsed_tool_calls"):
        if m.get(k):
            d[k] = [tc.model_dump() if hasattr(tc, "model_dump") else str(tc) for tc in m[k]]
    if m.get("name"):
        d["name"] = m["name"]
    return d


# ---------------------------------------------------------------- summary


def summarize(out_dir: Path) -> dict:
    by_n: dict[int, list[dict]] = defaultdict(list)
    path = out_dir / "results.jsonl"
    if not path.exists():
        raise SystemExit(f"no results in {out_dir}")
    for line in open(path):
        r = json.loads(line)
        by_n[r["n"]].append(r)

    rows = []
    for n in sorted(by_n):
        rs = by_n[n]
        mean = lambda key: float(np.mean([r[key] for r in rs]))  # noqa: E731
        stops = Counter(r["stop_reason"] for r in rs)
        rows.append({
            "n": n, "pieces": n * n, "cell": rs[0]["cell"], "rollouts": len(rs),
            "direct": mean("direct"), "neighbors": mean("neighbors"), "perfect": mean("perfect"),
            "finished": mean("finished"), "placed": mean("placed_frac"),
            "random_direct": mean("random_direct"), "random_neighbors": mean("random_neighbors"),
            "turns": mean("turns"), "noops": mean("noops"), "parse_errors": mean("parse_errors"),
            "sampled_tokens": mean("sampled_tokens"), "prompt_tokens": mean("prompt_tokens"),
            "stops": dict(stops.most_common()),
        })
    summary = {"by_size": rows, "rollouts": sum(len(v) for v in by_n.values())}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def print_summary(summary: dict) -> None:
    hdr = (f"{'n':>3} {'pcs':>4} {'cell':>4} {'k':>3} | {'direct':>6} {'nbrs':>6} {'perf':>5} {'fin':>5} {'placed':>6} | "
           f"{'rnd_dir':>7} {'rnd_nbr':>7} | {'turns':>5} {'noops':>5} {'samp_tok':>8} {'prompt':>7}  stops")
    print(hdr)
    print("-" * len(hdr))
    for r in summary["by_size"]:
        stops = ", ".join(f"{k}:{v}" for k, v in r["stops"].items())
        print(f"{r['n']:>3} {r['pieces']:>4} {r['cell']:>4} {r['rollouts']:>3} | {r['direct']:>6.3f} {r['neighbors']:>6.3f} "
              f"{r['perfect']:>5.2f} {r['finished']:>5.2f} {r['placed']:>6.2f} | {r['random_direct']:>7.3f} "
              f"{r['random_neighbors']:>7.3f} | {r['turns']:>5.1f} {r['noops']:>5.1f} {r['sampled_tokens']:>8.0f} "
              f"{r['prompt_tokens']:>7.0f}  {stops}")


# ---------------------------------------------------------------- run


def prompt_tokens(env) -> int:
    msgs = env.message_env.initial_messages
    return env.renderer.build_generation_prompt(msgs).length


async def run(args) -> Path | None:
    from rl.board import random_baseline
    from rl.env import EnvSettings, build_puzzle_env

    out_dir = runs_dir() / "eval" / args.name
    results_path = out_dir / "results.jsonl"
    cfg = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
           for k, v in vars(args).items() if k not in ("summarize", "dry_run")}
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v and k not in MAY_CHANGE_ON_RESUME}
        if diff:
            raise SystemExit(f"{cfg_path} exists with different settings {diff}. Use a new --name.")

    tasks = build_tasks(args)
    done = Counter()
    if results_path.exists():
        for line in open(results_path):
            done[json.loads(line)["task_id"]] += 1
    todo = [(t, k) for t in tasks for k in range(done[t.task_id], args.samples)]
    print(f"{len(tasks)} puzzles x {args.samples} samples ({len(parse_sizes(args.sizes))} sizes): "
          f"{sum(min(done[t.task_id], args.samples) for t in tasks)} done, {len(todo)} to run")

    renderer, renderer_name = make_renderer(args)
    settings = EnvSettings(max_turns=args.max_turns, max_generation_tokens=args.max_tokens)

    if args.dry_run:
        print(f"renderer={renderer_name}\n{'n':>3} {'pieces':>6} {'cell':>4} {'prompt_tokens':>13}")
        seen = set()
        for t in tasks:
            if t.rows in seen:
                continue
            seen.add(t.rows)
            env, _ = build_puzzle_env(t, renderer, settings)
            print(f"{t.rows:>3} {t.n_pieces:>6} {t.cell:>4} {prompt_tokens(env):>13}")
        return None

    import tinker
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.rl.rollouts import do_single_rollout

    print(f"Tinker key {key_fingerprint()} | model {args.model_path or args.model} | renderer {renderer_name}")
    context_window = args.context_window
    if context_window is None:
        caps = tinker.RestClient().get_server_capabilities().result()
        context_window = next((m.max_context_length for m in caps.supported_models if m.model_name == args.model),
                              None) or 65536
    settings.context_window = context_window
    sc = tinker.ServiceClient()
    client = await (sc.create_sampling_client(model_path=args.model_path) if args.model_path
                    else sc.create_sampling_client(base_model=args.model))
    policy = TinkerTokenCompleter(client, max_tokens=args.max_tokens, temperature=args.temperature,
                                  context_window=context_window)
    print(f"context_window={context_window} max_tokens/turn={args.max_tokens} max_turns={args.max_turns}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    baselines = {t.task_id: random_baseline(t.rows, t.cols, t.true_rc, np.random.default_rng(t.seed)) for t in tasks}

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = Counter()
    t0 = time.time()

    async def job(task, k: int):
        async with sem:
            try:
                env, tools = build_puzzle_env(task, renderer, settings)
                n_prompt = prompt_tokens(env)
                traj = await do_single_rollout(policy, env)
            except Exception as e:
                stats["job_errors"] += 1
                print(f"  ! {task.task_id}/{k}: {type(e).__name__}: {str(e)[:300]} (re-run to retry)", flush=True)
                return
        board = tools.board
        board.check()
        sc_ = board.scores()
        rnd = baselines[task.task_id]
        history = env.message_env.history[len(env.message_env.initial_messages):]
        rec = {
            "task_id": task.task_id, "image_id": task.image_id, "n": task.rows, "cell": task.cell, "seed": task.seed,
            "sample": k, **sc_, "finished": float(tools.finished),
            "random_direct": rnd["direct"], "random_neighbors": rnd["neighbors"],
            "stop_reason": str(traj.stop_reason), "turns": len(traj.transitions),
            "noops": board.counts["noops"], "counts": dict(board.counts),
            "parse_errors": int(sum(t.metrics.get("parse_error", 0) for t in traj.transitions)),
            "sampled_tokens": sum(len(t.ac.tokens) for t in traj.transitions), "prompt_tokens": n_prompt,
            "final_grid": board.grid.tolist(), "true_rc": task.true_rc.tolist(),
            "transcript": [_msg_to_json(m) for m in history],
        }
        if traj.transitions and str(traj.stop_reason) not in ("completed", "tool_stopped", "StopReason.COMPLETED",
                                                              "StopReason.TOOL_STOPPED"):
            # a cut-off turn may not reach the env's history: keep the end of the last sampled turn
            rec["last_turn_tail"] = renderer.tokenizer.decode(traj.transitions[-1].ac.tokens)[-3000:]
        async with lock:
            with open(results_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["done"] += 1
            print(f"  [{stats['done']}/{len(todo)}] {time.time() - t0:5.0f}s  {task.task_id}#{k}: direct {sc_['direct']:.2f} "
                  f"nbrs {sc_['neighbors']:.2f} placed {sc_['placed_frac']:.2f} fin {int(tools.finished)} "
                  f"turns {rec['turns']} noops {rec['noops']} stop={rec['stop_reason']}", flush=True)

    await asyncio.gather(*(job(t, k) for t, k in todo))
    if stats["job_errors"]:
        print(f"\n{stats['job_errors']} rollouts failed: re-run the same command to retry them.")
    return out_dir


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.summarize:
        print_summary(summarize(args.summarize))
        return
    if not args.name:
        raise SystemExit("--name is required")
    out_dir = asyncio.run(run(args))
    if out_dir is not None and (out_dir / "results.jsonl").exists():
        print()
        print_summary(summarize(out_dir))


if __name__ == "__main__":
    main()
