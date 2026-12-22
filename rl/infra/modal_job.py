"""Run any repo script on Modal (CPU container) with the personal Tinker key, so long jobs survive the laptop
closing. Ported from monitoring-detecting-reward-hacking's infra/modal_job.py (itself generalized from vals-hacks),
plus a data Volume for the processed SA-1B images.

    uv run modal run rl/infra/modal_job.py --wait scripts/check_tinker.py --list-only   # short: wait, stream output
    uv run modal run --detach rl/infra/modal_job.py scripts/<job>.py <its args...>       # long: keeps running
    uv run modal run --detach rl/infra/modal_job.py --gpu scripts/<job>.py <its args...> # on a GPU (default L4)
    uv run modal run rl/infra/modal_job.py --pull <path under runs/>                     # runs Volume -> ./runs/<path>
    uv run modal run rl/infra/modal_job.py --push-data [processed eval ...]              # ./data/<dir> -> data Volume

Without --wait the job is spawned and the command returns, so always pass --detach then (otherwise the app
stops, and the job with it, when the command exits).

--gpu runs the script in a CUDA container on a Modal GPU instead: `--gpu` for the default (GPU_DEFAULT), or
`--gpu=T4`, `--gpu=A10G`, `--gpu=A100` etc. for another type. It is for the PyTorch training scripts
(train_embedder.py, train_solver.py, train_comparator.py), which pick CUDA on their own; GPU jobs don't get the
Tinker secret. --wait and --gpu go before the script path, in any order.

Everything after the script path is passed to the script untouched. Inside the container the repo is at
/root/repo (the cwd), `runs_dir()` is the runs Volume (committed every 30 s, so scripts writing under it can
resume and be pulled while they run) and `data_dir()` / INTERLOCK_DATA_DIR is the data Volume. Jobs should treat
the data Volume as read-only: it isn't committed.

After changing dependencies, regenerate the container's pinned requirements (see rl/infra/modal_requirements.txt).
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

REPO_MOUNT = "/root/repo"
_HERE = Path(__file__).resolve()
# Locally this file is <repo>/rl/infra/modal_job.py. In the container Modal mounts it as /root/modal_job.py
# (no grandparent folder), and the repo itself is at REPO_MOUNT; `rl` is importable there via add_local_python_source.
_ROOT = _HERE.parents[2] if _HERE.parent.name == "infra" else Path(REPO_MOUNT)
if (_ROOT / "rl" / "infra").is_dir():
    sys.path.insert(0, str(_ROOT))

import modal  # noqa: E402

from rl.infra.config import (  # noqa: E402
    DATA_MOUNT,
    DATA_VOLUME_NAME,
    MODAL_APP_PREFIX,
    MODAL_TINKER_SECRET,
    RUNS_MOUNT,
    RUNS_VOLUME_NAME,
    data_dir,
)

PYTHON_VERSION = "3.11"   # keep equal to .python-version
TORCH_VERSION = "2.14.1"  # keep equal to uv.lock; CPU jobs install it from the CPU wheel index
GPU_DEFAULT = "L4"        # --gpu with no type; plenty for the ~8M-param solver and the edge embedder
RUNS_VOLUME = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)
DATA_VOLUME = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)

# data/raw holds the signed SA-1B links file, which is tied to your account: never upload it.
PUSHABLE_DATA = ("processed", "eval")


def _image(torch_index_url: str | None) -> modal.Image:
    """The job image. torch_index_url None installs torch from PyPI, whose Linux wheel is the CUDA build (its
    nvidia-* libraries come with it as dependencies); the other pinned deps are the same for CPU and GPU jobs."""
    torch_index = {"index_url": torch_index_url} if torch_index_url else {}
    return (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .apt_install("git")  # the cookbook records the code state with git when it starts logging
        .pip_install(f"torch=={TORCH_VERSION}", **torch_index)
        .pip_install_from_requirements(str(_ROOT / "rl" / "infra" / "modal_requirements.txt"), extra_options="--no-deps")
        .env({"INTERLOCK_RUNS_DIR": RUNS_MOUNT, "INTERLOCK_DATA_DIR": DATA_MOUNT, "PYTHONUNBUFFERED": "1"})
        .add_local_python_source("rl")
        .add_local_dir(
            str(_ROOT),
            REPO_MOUNT,
            ignore=[".git", ".claude", ".venv", ".env", ".pytest_cache", "data", "runs", "notebooks", "frontend",
                    "ckpt", "**/runs", "**/checkpoints", "**/__pycache__", "**/*.pyc"],
        )
    )


image = _image("https://download.pytorch.org/whl/cpu")
gpu_image = _image(None)
app = modal.App(f"{MODAL_APP_PREFIX}-job", image=image)


def _committer(stop: threading.Event, every_s: float = 30.0) -> None:
    while not stop.wait(every_s):
        try:
            RUNS_VOLUME.commit()
        except Exception as e:
            print(f"[modal_job] volume commit failed: {type(e).__name__}: {e}", flush=True)


@app.function(
    secrets=[modal.Secret.from_name(MODAL_TINKER_SECRET)],
    # rollouts run as asyncio tasks in one process, so extra cores help only with work that releases the GIL
    # (tokenizer, some PIL/numpy); the memory is for a training step's 512 in-flight rollouts and their images
    cpu=4.0,
    memory=16384,
    timeout=24 * 3600,
    volumes={RUNS_MOUNT: RUNS_VOLUME, DATA_MOUNT: DATA_VOLUME},
)
def run_script(script: str, args: list[str]) -> None:
    _run(script, args)


@app.function(
    image=gpu_image,
    gpu=GPU_DEFAULT,  # main() swaps the type with .with_options(gpu=...) for --gpu=<type>
    cpu=4.0,          # cutting + embedding the piece vector cache runs on the CPU side
    memory=16384,
    timeout=24 * 3600,
    volumes={RUNS_MOUNT: RUNS_VOLUME, DATA_MOUNT: DATA_VOLUME},
)
def run_script_gpu(script: str, args: list[str]) -> None:
    import torch

    print(f"[modal_job] torch {torch.__version__}, cuda {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)
    _run(script, args)


def _run(script: str, args: list[str]) -> None:
    import runpy

    os.chdir(REPO_MOUNT)
    sys.path.insert(0, REPO_MOUNT)
    for vol in (RUNS_VOLUME, DATA_VOLUME):
        try:
            vol.reload()
        except RuntimeError as e:  # a retry in the same container still has files open
            print(f"[modal_job] volume reload skipped ({e})", flush=True)
    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    try:
        sys.argv = [script, *args]
        runpy.run_path(script, run_name="__main__")
    finally:
        stop.set()
        RUNS_VOLUME.commit()


def pull(rel: str) -> None:
    rel = rel.strip("/")
    dest, n = _ROOT / "runs" / rel, 0
    for entry in RUNS_VOLUME.iterdir(rel, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        out = _ROOT / "runs" / entry.path
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            for chunk in RUNS_VOLUME.read_file(entry.path):
                f.write(chunk)
        n += 1
    print(f"pulled {n} files -> {dest}")


def push_data(subdirs: list[str]) -> None:
    """Upload ./data/<subdir> (or $INTERLOCK_DATA_DIR/<subdir>) to the data Volume at /<subdir>, overwriting."""
    for sub in subdirs or ["processed"]:
        if sub not in PUSHABLE_DATA:
            sys.exit(f"refusing to push data/{sub}: only {', '.join(PUSHABLE_DATA)} can go to the data Volume")
        local = data_dir() / sub
        files = [p for p in local.rglob("*") if p.is_file() and p.name != ".gitkeep"] if local.is_dir() else []
        if not files:
            sys.exit(f"nothing to push in {local} (run scripts/download.py and scripts/preprocess.py first)")
        with DATA_VOLUME.batch_upload(force=True) as batch:
            batch.put_directory(str(local), f"/{sub}")
        print(f"pushed {len(files)} files: {local} -> {DATA_VOLUME_NAME}:/{sub}")


@app.local_entrypoint()
def main(*argv: str) -> None:
    argv = list(argv)
    if argv[:1] == ["--"]:  # tolerate a leading separator
        argv = argv[1:]
    if argv[:1] == ["--pull"]:
        if len(argv) != 2:
            sys.exit("usage: modal run rl/infra/modal_job.py --pull <path under runs/>")
        pull(argv[1])
        return
    if argv[:1] == ["--push-data"]:
        push_data(argv[1:])
        return
    wait, gpu = False, None
    while argv and (argv[0] in ("--wait", "--gpu") or argv[0].startswith("--gpu=")):
        flag = argv.pop(0)
        if flag == "--wait":
            wait = True
        else:
            gpu = flag.partition("=")[2] or GPU_DEFAULT
    if not argv or not argv[0].endswith(".py"):
        sys.exit("usage: modal run [--detach] rl/infra/modal_job.py [--wait] [--gpu[=TYPE]] <script.py> [script args...]")
    script, args = argv[0], argv[1:]
    if not (_ROOT / script).is_file():
        sys.exit(f"no such script in the repo: {script}")
    if gpu is None:
        fn, where = run_script, f"Modal CPU (Tinker secret: {MODAL_TINKER_SECRET})"
    else:
        fn = run_script_gpu if gpu == GPU_DEFAULT else run_script_gpu.with_options(gpu=gpu)
        where = f"Modal GPU {gpu}"
    if wait:  # short jobs: run in the foreground and stream the output here
        fn.remote(script, args)
        return
    call = fn.spawn(script, args)
    print(
        f"started {script} on {where}\n"
        f"  app id:  {app.app_id}\n  call id: {call.object_id}\n"
        f"  logs:    uv run modal app logs {app.app_id}\n"
        f"  stop:    uv run modal app stop -y {app.app_id}\n"
        f"  pull:    uv run modal run rl/infra/modal_job.py --pull <path under runs/>",
        flush=True,
    )
