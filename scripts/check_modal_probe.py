"""Runs INSIDE a Modal job container, launched by scripts/check_modal.py; not meant to be run by hand.

Writes runs/_checks/<token>/<mode>.json describing what the job sees: which Tinker key (fingerprint only),
which credential-like env vars exist (names only), whether .env leaked into the image, where outputs go,
and whether Tinker answers. check_modal.py pulls the file back and checks it.
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl.infra.config import BASE_MODEL, data_dir, key_fingerprint, runs_dir  # noqa: E402


def main() -> None:
    token, mode = sys.argv[1], sys.argv[2]
    report: dict = {
        "mode": mode,
        "started_at": time.time(),
        "tinker_key_fingerprint": key_fingerprint(),
        "credential_env_names": sorted(
            k for k in os.environ if any(s in k.upper() for s in ("TINKER", "ANTHROPIC", "OPENAI", "HF_TOKEN"))
        ),
        "dotenv_in_image": (ROOT / ".env").exists(),
        "cwd": os.getcwd(),
        "runs_dir": str(runs_dir()),
        "data_dir": str(data_dir()),
        "data_processed_files": sum(1 for p in (data_dir() / "processed").rglob("*") if p.is_file())
        if (data_dir() / "processed").is_dir() else 0,
    }
    try:  # the interlock package and its heavy deps (torch, scipy) import in the container
        from interlock.data_collection import cutting, dataset  # noqa: F401

        report["interlock_import_ok"] = True
    except Exception as e:
        report["interlock_import_ok"] = False
        report["interlock_import_error"] = f"{type(e).__name__}: {e}"[:500]
    try:
        import tinker

        caps = tinker.RestClient().get_server_capabilities().result()
        names = [m.model_name for m in caps.supported_models]
        report["tinker_ok"] = True
        report["base_model"] = BASE_MODEL
        report["tinker_has_base_model"] = BASE_MODEL in names
    except Exception as e:
        report["tinker_ok"] = False
        report["tinker_error"] = f"{type(e).__name__}: {e}"[:500]

    out = runs_dir() / "_checks" / token / f"{mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
