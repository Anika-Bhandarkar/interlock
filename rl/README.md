# rl

RL on interlock puzzles. **Tinker** samples and trains LoRA adapters; **Modal** runs long jobs in a CPU container
so they survive the laptop closing; checkpoints go to the **Hugging Face Hub**. The infrastructure is ported from
`monitoring-detecting-reward-hacking` (which generalized `vals-hacks`'); the puzzle environment isn't built yet.

## Setup

```bash
uv sync                       # installs the rl dependency group too (skipped on Intel Macs: tinker-cookbook needs torch>=2.10)
cp .env.example .env          # then paste the PERSONAL Tinker key into TINKER_API_KEY
uv run modal token new        # only if ~/.modal.toml isn't set up yet
```

**Accounts.** Tinker is billed to the personal account only. Locally the key comes from `.env`, which overrides
any `TINKER_API_KEY` in the shell; on Modal, jobs get exactly one Modal Secret, `tinker-api-personal`. Scripts
print the key's last 4 characters, so you can check the two match.

## Files

| File | What it does |
|---|---|
| `rl/infra/config.py` | Account and Modal names, `.env` loading, `runs_dir()` and `data_dir()` (Modal Volumes when running there, `./runs` and `./data` locally), `BASE_MODEL` |
| `rl/infra/modal_job.py` | Runs any repo script in a Modal CPU container with the Tinker key, the runs Volume and the data Volume; `--gpu[=TYPE]` runs it on a Modal GPU with CUDA torch instead (no Tinker key); `--pull` copies outputs back, `--push-data` uploads processed images |
| `rl/infra/modal_requirements.txt` | Pinned container deps from `uv.lock`. Regenerate with `uv run python rl/infra/export_requirements.py` after changing deps |
| `rl/infra/hf_publish.py` | Tinker checkpoint → PEFT adapter or merged weights → private Hub repo, one branch per checkpoint, with provenance |
| `scripts/check_tinker.py` | Smoke test: key fingerprint, model list, one sample |
| `scripts/check_modal.py` | Smoke test of Modal jobs end to end, foreground and detached (runs `check_modal_probe.py` in the container) |
| `scripts/check_hf.py` | Smoke test of Hub uploads on scratch repos; `--tinker-path` also tests a real adapter export |
| `scripts/push_to_hf.py` | Export and upload a checkpoint, or upload any folder (`--repo-type dataset` for rollouts) |
| `scripts/run_detached.py` | Runs a long local command detached, with `caffeinate`, logging to a file |

## Running jobs

Run the smoke tests once before launching anything:

```bash
uv run python scripts/check_tinker.py       # local key, models, one sample (< 1 cent)
uv run python scripts/check_modal.py        # Modal jobs end to end (~3 min, < $0.01)
uv run python scripts/check_hf.py           # Hub token and uploads (free)
```

```bash
uv run modal run rl/infra/modal_job.py --push-data                                  # once: data/processed -> data Volume
uv run modal run rl/infra/modal_job.py --wait scripts/check_tinker.py --list-only    # short job, wait for output
uv run modal run --detach rl/infra/modal_job.py scripts/<job>.py <args...>           # long job
uv run modal run --detach rl/infra/modal_job.py --gpu scripts/<job>.py <args...>     # long job on a GPU (L4; --gpu=A100 etc.)
uv run modal run rl/infra/modal_job.py --pull <path under runs/>                     # copy outputs to ./runs
uv run python scripts/run_detached.py runs/<log>.out -- uv run python scripts/<job>.py <args...>
```

Jobs should write outputs under `runs_dir()` (committed to the Volume every 30 s) and read images from
`data_dir()`. Only `data/processed` and `data/eval` can be pushed: `data/raw` holds the signed SA-1B links file,
which is tied to your account. SA-1B is research-only, so the data Volume stays private.

## Puzzle environment and baseline eval

| File | What it does |
|---|---|
| `rl/puzzle.py` | `make_task(image, n, seed)`: an n x n puzzle with shuffled piece IDs and `true_rc` (row, col) truth. Cell = min(100, 400 // n): 100 px up to 4 x 4, 26 px at 15 x 15 |
| `rl/board.py` | `Board`: place / remove with the grid-loc invariant, text render, scores (`direct`, `neighbors`, `perfect`, empty cells count as wrong), random baseline |
| `rl/env.py` | The cookbook tool env: every piece as an image with its ID, tools `place(piece, row, col)` / `remove(piece)` / `finish()` run in order, the board shown after each turn. Same env for evals and RL |
| `scripts/eval_baseline.py` | Inference-only eval over grid sizes (default 2-15, 5 puzzles each), resumable, per-size summary against random placement |

```bash
uv run python scripts/eval_baseline.py --name base-9b --dry-run       # prompt tokens per size, no sampling
uv run python scripts/eval_baseline.py --name base-9b                 # Qwen3.5-9B, thinking on
uv run python scripts/eval_baseline.py --name base-9b-nothink --renderer qwen3_5_disable_thinking
uv run python scripts/eval_baseline.py --summarize runs/eval/base-9b
```

Each piece costs ~70 prompt tokens (Qwen3.5 upscales small images to 256 x 256), so prompts run from ~1k tokens (2 x 2)
to ~17k (15 x 15). With thinking on and 8k tokens per turn, Qwen3.5-9B tends to reason past the budget on turn 1
without placing anything; see `--max-tokens` and `--max-turns`.

## RL training

| File | What it does |
|---|---|
| `rl/dataset.py` | The cookbook `RLDatasetBuilder`: each group is one train-split puzzle rolled out `group_size` times; grid sizes follow a size mix that is exact over the run; the test set is the val puzzles `eval_baseline.py` uses |
| `scripts/train_rl.py` | Runs `tinker_cookbook.rl.train` (LoRA, GRPO-style group-centered rewards) on a size mix; resumable; `--init-from` chains rounds |

`--sizes` lists grid sides in order (ranges allowed); `--freqs` gives one relative weight per side, in the same order
(normalized; uniform if omitted). Each round is its own `--name`; the next round starts from the last one's final
weights with `--init-from <name>`:

```bash
# check the mix, first batches and prompt tokens; free, writes nothing
uv run python scripts/train_rl.py --name r1-small --sizes 3,4,5 --freqs 1,2,2 --dry-run

# round 1 on Modal, then round 2 on bigger puzzles from round 1's weights
uv run modal run --detach rl/infra/modal_job.py scripts/train_rl.py --name r1-small --sizes 3,4,5 --freqs 1,2,2
uv run modal run --detach rl/infra/modal_job.py scripts/train_rl.py --name r2-mid --sizes 4-8 --init-from r1-small

uv run modal run rl/infra/modal_job.py --pull rl/r1-small   # metrics.jsonl, checkpoints.jsonl, rollouts
```

Defaults: 100 steps x 64 puzzles x 8 rollouts (512 per step), LoRA rank 32, lr 1e-5, 8192 tokens per turn, 30 turns, eval every 10
steps on val sizes 3, 9, 15 (5 puzzles each, comparable with the baseline runs), checkpoint every 10 steps. Groups
whose rollouts all score the same are dropped (no advantage), and a group that errors is skipped. `metrics.jsonl`
has the reward and env metrics overall and per size (`size_NN/...`). Re-running the same command resumes from the
last checkpoint; changing anything but `--eval-every` / `--save-every` needs a new `--name`. To evaluate a
checkpoint on every size, pass its `sampler_path` from `checkpoints.jsonl` to `eval_baseline.py --model-path`.

**Speed.** Each step's 512 rollouts already run concurrently: the model's generation happens on Tinker, and the job
process only renders prompts and runs tools. By default a step samples everything, then trains, so the slowest
rollout holds up the step. Two flags overlap the two:

- `--stream-minibatches N` trains on each 1/N of the step's puzzles as soon as they finish, while the rest are still
  sampling. Still on-policy. N must divide `--groups-per-batch`; it can be changed when resuming.
- `--async-steps-ahead K` lets sampling run up to K steps ahead of training, so the update can use rollouts from
  weights up to K steps old. The loss defaults to `stable_reinforce`, which corrects for that. Most useful with
  thinking, where rollout lengths range from ~1k to the full budget. Start with K = 1.

Independent runs (a learning-rate sweep, other size mixes, 4B vs 9B) can run at the same time as separate Modal
jobs; curriculum rounds can't, since each starts from the last. Modal jobs get 4 CPUs and 16 GB.

## Publishing checkpoints

```bash
uv run python scripts/push_to_hf.py --tinker-path tinker://<run>/weights/step-0040 \
    --repo-id <hf-user>/interlock-rl-v1 --revision step-0040
```

Repos are private by default. Checkpoints from the competitive multi-agent runs are trained toward misaligned
behavior: say so with `--card-notes`.
