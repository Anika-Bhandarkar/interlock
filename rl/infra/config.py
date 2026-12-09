"""The accounts, Modal objects and paths the RL code uses, in one place. Stdlib only, so it imports anywhere,
including inside Modal containers.

Tinker is billed to the personal account only:
- locally, from TINKER_API_KEY in .env (loaded with override=True, so a key exported in the shell can't
  silently bill another account);
- on Modal, from the one Modal Secret below.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The only Modal Secret jobs attach. It holds TINKER_API_KEY for the personal Tinker account.
MODAL_TINKER_SECRET = "tinker-api-personal"

MODAL_APP_PREFIX = "interlock"
RUNS_VOLUME_NAME = "interlock-runs"   # job outputs on Modal; pulled to ./runs
RUNS_MOUNT = "/runs"
DATA_VOLUME_NAME = "interlock-data"   # processed SA-1B images; private, never redistributed (research-only license)
DATA_MOUNT = "/data"

# Default model for smoke tests and exports. Placeholder until the image-input spike picks the RL base model.
BASE_MODEL = "Qwen/Qwen3.5-9B"


def load_env() -> None:
    """Load .env, letting it override the shell. No-op inside Modal (no .env is shipped there)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env", override=True)


def runs_dir() -> Path:
    """Where jobs write outputs: the runs Volume on Modal, ./runs locally."""
    return Path(os.environ.get("INTERLOCK_RUNS_DIR", ROOT / "runs"))


def data_dir() -> Path:
    """The data folder: the data Volume on Modal, ./data locally. Same variable the data scripts read."""
    return Path(os.environ.get("INTERLOCK_DATA_DIR", ROOT / "data"))


def key_fingerprint(var: str = "TINKER_API_KEY") -> str:
    """Last 4 characters of a key, to confirm which account is in use without printing the key."""
    v = os.environ.get(var, "")
    return f"...{v[-4:]}" if len(v) >= 8 else "(not set)"
