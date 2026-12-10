"""Regenerate rl/infra/modal_requirements.txt from uv.lock: the project's main deps plus the rl group, without torch
and CUDA packages (the Modal image installs torch from the CPU wheel index). Run after changing dependencies:

    uv run python rl/infra/export_requirements.py
"""

import re
import subprocess
from pathlib import Path

OUT = Path(__file__).with_name("modal_requirements.txt")
HEADER = """\
# Pinned deps for the Modal job container (rl/infra/modal_job.py): the project's main deps plus the rl group, from
# uv.lock, minus torch/CUDA (torch is installed separately from the CPU wheel index). Regenerate after changing deps:
#   uv run python rl/infra/export_requirements.py
"""
SKIP = re.compile(r"^(torch|triton|nvidia-|cuda-)")


def main() -> None:
    out = subprocess.run(
        ["uv", "export", "--no-default-groups", "--group", "rl", "--no-hashes", "--no-emit-project",
         "--format", "requirements-txt"],
        cwd=OUT.parents[2], check=True, capture_output=True, text=True,
    ).stdout
    lines = [ln for ln in out.splitlines() if not SKIP.match(ln)]
    OUT.write_text(HEADER + "\n".join(lines) + "\n")
    print(f"wrote {OUT} ({sum(1 for ln in lines if ln and ln[0].isalpha())} packages)")


if __name__ == "__main__":
    main()
