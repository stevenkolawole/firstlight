"""Replay the paper's check table from the records in ``firstlight/data``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .check import calibrate

DATA = Path(__file__).parent / "data"
# The research records label builds PASS, WARN and FAIL; the glossary calls them correct,
# degraded and broken.
LABEL = {"PASS": "correct", "WARN": "degraded", "FAIL": "broken"}
# The label rule of the paper (docs/glossary.md), applied to the host simulation's accuracy.
CORRECT_SHARE = 0.95


@dataclass(frozen=True)
class Misses:
    """The result of one signal on one held-out set, at a threshold set on other builds.

    Parameters
    ----------
    missed : int
        The broken builds that pass.
    broken : int
        The broken builds in the set.
    flagged : int
        The correct builds that fail.
    correct : int
        The correct builds in the set.
    """

    missed: int
    broken: int
    flagged: int
    correct: int


def _read(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def _misses(train: list[tuple[float, str]], test: list[tuple[float, str]]) -> Misses:
    """Return the misses on ``test`` at the lowest score of a correct build in ``train``."""
    threshold = calibrate(train)
    return Misses(
        missed=sum(s >= threshold for s, lab in test if lab == "broken"),
        broken=sum(lab == "broken" for _, lab in test),
        flagged=sum(s < threshold for s, lab in test if lab == "correct"),
        correct=sum(lab == "correct" for _, lab in test),
    )


def replay() -> dict[str, dict[str, Misses]]:
    """Return the misses of each signal on the held-out phones and on the A100.

    Each threshold is the lowest score of a correct build on the set that sets it: the first
    phone set for the phones, the L40S builds for the A100. The host simulation needs no
    threshold: a broken build passes it when its simulated graph is correct by the label rule.

    Returns
    -------
    dict[str, dict[str, Misses]]
        For each signal, the misses on ``phones`` and on ``a100``, where they are recorded.
    """
    first = _read("phone_first_set.json")["builds"]
    held = _read("phone_held_out.json")["rows"]
    gpu = [r for r in _read("gpu_builds.json")["rows"] if r.get("verdict")]
    l40s = [r for r in gpu if r["gpu"] == "l40s"]
    a100 = [r for r in gpu if r["gpu"] == "a100"]

    def phones(train, test):
        return _misses(
            [(train(b), LABEL[b["label"]]) for b in first],
            [(test(r), LABEL[r["label"]]) for r in held],
        )

    def gpus(key):
        return _misses(
            [(r[key], LABEL[r["verdict"]]) for r in l40s],
            [(r[key], LABEL[r["verdict"]]) for r in a100],
        )

    sim = {(r["task"], r["prec"]): r["sim_exact_s8"] for r in _read("host_simulation.json")["rows"]}
    broken = [r for r in held if LABEL[r["label"]] == "broken"]
    simulated = [r for r in broken if (r["task"], r["prec"]) in sim]
    passed = sum(sim[r["task"], r["prec"]] >= CORRECT_SHARE * r["host_exact_s8"] for r in simulated)
    # The first set stores 1 - cosine and 1 - agreement; the held-out set stores the values.
    return {
        "hidden state, iteration 2": {
            "phones": phones(lambda b: 1 - b["scores"]["cosdist_fp32_s2"], lambda r: r["phi_s2_H"]),
            "a100": gpus("cos_l2"),
        },
        "hidden state, iteration 1": {"a100": gpus("cos_l1")},
        "output agreement, iteration 2": {
            "phones": phones(
                lambda b: 1 - b["scores"]["pred_agree_s2"], lambda r: r["pred_agree_s2"]
            ),
            "a100": gpus("agree_loop2"),
        },
        "host simulation": {"phones": Misses(passed, len(simulated), 0, 0)},
    }
