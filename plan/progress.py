"""Print how far FirstLight is from its release: a bar over the parts, and the targets that pass."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

PLAN = Path(__file__).parent
REPO = PLAN.parent


def targets_passing() -> tuple[int, int]:
    """Return (targets whose tests pass, all targets), from one run of the test suite."""
    total = len(yaml.safe_load((PLAN / "targets.yaml").read_text())["targets"])
    tests = (REPO / "tests").glob("test_*.py")
    named = {t for f in tests for t in re.findall(r'TARGETS\["(\w+)"\]', f.read_text())}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(REPO / "tests")], capture_output=True
    )
    return (len(named) if run.returncode == 0 else 0), total


def main() -> None:
    parts = yaml.safe_load((PLAN / "progress.yaml").read_text())["parts"]
    share = sum(p["weight"] * p["done"] for p in parts) / sum(p["weight"] for p in parts)
    passed, total = targets_passing()
    bar = "#" * round(40 * share) + "." * (40 - round(40 * share))
    print(f"release |{bar}| {100 * share:.0f}%   targets {passed}/{total}")
    for p in parts:
        print(f"  {100 * p['done']:>4.0f}%  {p['name']}")


if __name__ == "__main__":
    main()
