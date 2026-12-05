"""Register the slow and aihub markers and keep the record of which slow tests passed.

The record, plan/slow_passed.json, is committed on purpose: it shows which slow tests passed
without rerunning them. Each entry holds the digest of the sources it passed on.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
RECORD = ROOT / "plan" / "slow_passed.json"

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
    digest = hashlib.sha256()
    sources = [*(ROOT / "firstlight").glob("*.py"), *(ROOT / "tests").glob("*.py")]
    for source in sorted(sources):
        digest.update(source.name.encode() + source.read_bytes())
    new = {k: v for k, v in old.items() if k not in _failed}
    new.update({k: digest.hexdigest() for k in _passed})
    RECORD.write_text(json.dumps(dict(sorted(new.items())), indent=1) + "\n")
