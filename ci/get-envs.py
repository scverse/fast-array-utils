# /// script
# requires-python = ">=3.12"
# dependencies = [ "hatch", "packaging", "pyyaml" ]
# ///
# SPDX-License-Identifier: MPL-2.0
"""Write the hatch test environments to GITHUB_OUTPUT and check that codecov.yml matches them."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from packaging.version import Version


env = {k: v for k, v in os.environ.items() if k != "FORCE_COLOR"}
cmd = [sys.executable, "-m", "hatch", "env", "show", "--json"]
all_envs = json.loads(subprocess.run(cmd, env=env, check=True, capture_output=True, text=True).stdout)  # noqa: S603
envs = [dict(name=k, python=v["python"]) for k, v in all_envs.items() if k.startswith("hatch-test")]
outputs = dict(
    envs=envs,
    pythons=sorted({e["python"] for e in envs}, key=Version),
    latest_full=max(
        (e for e in envs if e["name"].endswith("-full")),
        key=lambda e: Version(e["python"]),
    ),
)
with Path(os.environ["GITHUB_OUTPUT"]).open("a") as f:
    for k, v in outputs.items():
        print(f"{k.replace('_', '-')}={json.dumps(v)}", file=f)
        print(f"{k}: {v}")

# the test job uploads once per environment, plus once for the latest full environment on macOS
expected = len(envs) + 1
config = yaml.safe_load(Path("codecov.yml").read_text())
for key, actual in {
    "codecov.notify.after_n_builds": config["codecov"]["notify"]["after_n_builds"],
    "comment.after_n_builds": config["comment"]["after_n_builds"],
}.items():
    if actual != expected:
        sys.exit(f"::error file=codecov.yml::{key} is {actual}, but the test job uploads {expected} coverage reports")
