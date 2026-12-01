"""Register the slow and aihub markers and keep the record of which slow tests passed.

The record, plan/slow_passed.json, is committed on purpose: plan/progress.py counts a slow
target from it without rerunning the slow tests. Each entry holds the digest of the sources it
passed on, and progress.py counts an entry only while the sources still have that digest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "plan"))

from progress import RECORD, source_digest  # noqa: E402

_passed: set[str] = set()
_failed: set[str] = set()


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs for minutes; left out unless -m slow is given")
    config.addinivalue_line(
        "markers", "aihub: uses Qualcomm AI Hub; skipped unless FIRSTLIGHT_AIHUB=1 is set"
    )


def pytest_runtest_logreport(report):
    if report.when == "call" and "slow" in report.keywords:
        (_passed if report.passed else _failed).add(report.nodeid)


def pytest_sessionfinish(session):
    if not (_passed or _failed):
        return
    old = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    digest = source_digest()
    new = {k: v for k, v in old.items() if k not in _failed}
    new.update({k: digest for k in _passed})
    RECORD.write_text(json.dumps(dict(sorted(new.items())), indent=1) + "\n")
