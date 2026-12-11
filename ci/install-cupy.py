# SPDX-License-Identifier: MPL-2.0
"""Install the `cupy` wheel for this machine’s GPU platform into the current environment, if there is a GPU.

`cupy` on PyPI is just an sdist, the wheels are in platform-specific packages.
"""

import shutil
import subprocess
import sys
from pathlib import Path


def _cupy_requirement() -> list[str] | None:
    if shutil.which("nvidia-smi"):
        # CUDA libraries are hosted on NVIDIA’s index
        return ["cupy-cuda13x", "--extra-index-url=https://pypi.nvidia.com", "--index-strategy=unsafe-best-match"]
    if Path("/dev/kfd").exists():  # AMD’s compute driver
        return ["cupy-rocm-7-0"]
    return None


if sys.version_info >= (3, 15):  # shortcut: no cp315 cupy wheels yet, drop once they exist
    print("No `cupy` wheels for this Python version, skipping GPU support.", file=sys.stderr)
elif (req := _cupy_requirement()) is None:
    print("Found neither an NVIDIA GPU (`nvidia-smi`) nor an AMD one (`/dev/kfd`), skipping GPU support.", file=sys.stderr)
elif (uv := shutil.which("uv")) is None:
    sys.exit("`uv` not found, can’t install `cupy`.")
else:
    subprocess.run([uv, "pip", "install", "--python", sys.executable, *req], check=True)  # noqa: S603
