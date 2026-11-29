"""Print how far FirstLight is from its release: a bar over the parts, and the targets that pass."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

PLAN = Path(__file__).parent
REPO = PLAN.parent
RECORD = PLAN / "slow_passed.json"


def source_digest() -> str:
    """Return the sha256 of the package and the tests, so a recorded pass can be tied to them."""
    h = hashlib.sha256()
    for f in sorted([*(REPO / "firstlight").glob("*.py"), *(REPO / "tests").glob("*.py")]):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def targets_by_test() -> dict[str, set[str]]:
    """Return the targets that each test function reads, keyed by its node id."""
    out = {}
    for f in (REPO / "tests").glob("test_*.py"):
        for name, body in re.findall(
            r"\ndef (test_\w+)(.*?)(?=\n(?:@|def )|\Z)", f.read_text(), re.S
        ):
            out[f"tests/{f.name}::{name}"] = set(re.findall(r'TARGETS\["(\w+)"\]', body))
    return out


def targets_passing() -> tuple[int, int]:
    """Return (targets whose tests pass, all targets).

    A target of the default suite counts when that suite passes. A target of a slow test counts
    when RECORD holds the test with the digest of the current sources.
    """
    total = len(yaml.safe_load((PLAN / "targets.yaml").read_text())["targets"])
    tests = targets_by_test()
    collect = [sys.executable, "-m", "pytest", "-q", "--collect-only", "-m", "slow"]
    listed = subprocess.run(collect, cwd=REPO, capture_output=True, text=True).stdout
    slow = {t for t in tests if t in listed}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=REPO, capture_output=True)
    passed = set()
    if run.returncode == 0:
        passed = set().union(set(), *(tests[t] for t in tests if t not in slow))
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    digest = source_digest()
    passed |= set().union(set(), *(tests[t] for t in slow if record.get(t) == digest))
    return len(passed), total


def main() -> None:
    parts = yaml.safe_load((PLAN / "progress.yaml").read_text())["parts"]

    def share(kinds: set[str]) -> float:
        """Return the weighted share done of these kinds, over the parts that have any."""
        done = held = 0.0
        for p in parts:
            sub = [x for x in p["subparts"] if x["kind"] in kinds]
            if sub:
                done += p["weight"] * sum(x["done"] for x in sub) / len(sub)
                held += p["weight"]
        return done / held

    passed, total = targets_passing()
    for label, kinds in (("agent checks", {"number", "task"}), ("human sign-off", {"human"})):
        done = share(kinds)
        bar = "#" * round(40 * done) + "." * (40 - round(40 * done))
        print(f"{label:>14} |{bar}| {100 * done:.0f}%")
    print(f"{'targets':>14}  {passed}/{total}")
    for p in parts:
        n = sum(x["done"] for x in p["subparts"])
        print(f"  {n}/{len(p['subparts'])}  {p['name']}")


if __name__ == "__main__":
    main()
