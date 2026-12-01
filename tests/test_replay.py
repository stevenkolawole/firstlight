"""Test that firstlight replay prints the targets of the check table."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from firstlight.__main__ import main

TARGETS = {
    t["id"]: t
    for t in yaml.safe_load((Path(__file__).parents[1] / "plan" / "targets.yaml").read_text())[
        "targets"
    ]
}


def test_replay_prints_the_misses_of_the_targets(capsys):
    assert main(["replay"]) == 0
    rows = {}
    for line in capsys.readouterr().out.splitlines()[1:-1]:
        signal, rest = re.split(r"\s{2,}", line, maxsplit=1)
        rows[signal] = [
            None if c == "-" else tuple(map(int, c.split()[::2][:2]))
            for c in re.split(r"\s{2,}", rest)
        ]
    phones, a100 = TARGETS["heldout_phones"]["value"], TARGETS["a100_transfer"]["value"]
    agreement = TARGETS["output_agreement_baseline"]["value"]
    flagged = phones["correct_flagged"] + a100["correct_flagged"]
    correct = phones["correct"] + a100["correct"]
    assert rows["hidden state, iteration 2"] == [
        (phones["broken_missed"], phones["broken"]),
        (a100["broken_missed"], a100["broken"]),
        (flagged, correct),
    ]
    assert rows["output agreement, iteration 2"][:2] == [
        (agreement["phones_missed"], phones["broken"]),
        (agreement["a100_missed"], a100["broken"]),
    ]
    # Not in plan/targets.yaml: the paper's silent_faults.tex (30 of the 46 simulated) and
    # tables/check.tex (2 of 16 at iteration 1).
    assert rows["host simulation"][0] == (30, 46)
    assert rows["hidden state, iteration 1"][1] == (2, 16)


def test_the_thresholds_come_from_the_builds_that_the_readme_counts():
    from firstlight.replay import LABEL, _read

    first = _read("phone_first_set.json")["builds"]
    l40s = [r for r in _read("gpu_builds.json")["rows"] if r.get("verdict") and r["gpu"] == "l40s"]
    assert sum(LABEL[b["label"]] == "correct" for b in first) == 65
    assert sum(LABEL[r["verdict"]] == "correct" for r in l40s) == 29
