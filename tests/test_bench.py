"""Test that firstlight bench reproduces the paper's check table and scores an outside detector."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

from firstlight.__main__ import main
from firstlight.bench import census
from firstlight.replay import LABEL, _read

TARGETS = {
    t["id"]: t
    for t in yaml.safe_load((Path(__file__).parents[1] / "plan" / "targets.yaml").read_text())[
        "targets"
    ]
}
# tables/check.tex of the paper (EdgeTTC_MLSys at 5013ee1): broken builds missed and correct
# builds flagged, on the held-out phones (47 broken, 24 correct) and on the A100 (16, 28).
# None is a cell that the table marks as not recorded.
CHECK_TABLE = [
    ("hidden_state_2", (0, 0), (0, 0)),
    ("hidden_state_1", None, (2, 0)),
    ("output_agreement_2", (5, 0), (8, 0)),
    ("output_agreement_1", (26, 4), None),
    ("projected_distance_8", (0, 0), None),
]
# Table tab:faults of the paper (scripts/fault_census.py): builds, broken and degraded for each
# device and toolchain.
FAULT_TABLE = {
    ("QNN", "phones"): (152, 59, 4),
    ("TensorRT", "GPUs"): (100, 32, 11),
    ("TensorRT", "Jetson AGX Xavier"): (14, 1, 2),
    ("TensorRT", "Jetson Nano"): (6, 0, 0),
    ("ONNX Runtime", "Raspberry Pi 4"): (4, 1, 0),
    ("ONNX Runtime", "server CPU"): (4, 1, 0),
}


def _bench(capsys, detector: str) -> dict[str, tuple[int, int, int, int] | None]:
    assert main(["bench", detector]) == 0
    out = {}
    for line in capsys.readouterr().out.splitlines()[1:]:
        part, *cells = re.split(r"\s{2,}", line)
        nums = [int(n) for c in cells[1:] for n in c.split(" of ")] if cells[0] != "-" else None
        out[part] = None if nums is None else tuple(nums)
    return out


@pytest.mark.parametrize(("detector", "phones", "a100"), CHECK_TABLE)
def test_bench_reproduces_each_cell_of_the_check_table(capsys, detector, phones, a100):
    rows = _bench(capsys, f"firstlight.bench:{detector}")
    for part, cell, broken, correct in (("phones", phones, 47, 24), ("a100", a100, 16, 28)):
        if cell is None:
            assert rows[part] is None
        else:
            assert rows[part] == (cell[0], broken, cell[1], correct)


def test_bench_scores_a_detector_from_a_file_outside_the_package(capsys, tmp_path):
    detector = tmp_path / "my_detector.py"
    detector.write_text("def score(signals):\n    return min(signals['cosine_2'], 0.99)\n")
    rows = _bench(capsys, f"{detector}:score")
    assert rows == {"phones": (0, 47, 0, 24), "a100": (0, 16, 0, 28)}


def test_bench_gives_exit_code_2_for_a_detector_that_does_not_exist(capsys):
    assert main(["bench", "firstlight.bench:no_such_detector"]) == 2
    assert "no_such_detector" in capsys.readouterr().err


def test_the_census_has_the_builds_and_the_broken_builds_of_the_paper():
    rows = [r for r in census() if "source" not in r]
    target = TARGETS["build_census"]["value"]
    assert len(rows) == target["builds"]
    assert sum(r["label"] == "broken" for r in rows) == target["broken"]
    group = {"phones_threshold": "phones", "phones_held_out": "phones"}
    group |= {"gpus_threshold": "GPUs", "gpus_held_out": "GPUs"}
    counts = Counter()
    for r in rows:
        key = (r["toolchain"], group.get(r["set"], r["device"]))
        counts[key] += 1
        counts[(*key, r["label"])] += 1
    for key, (builds, broken, degraded) in FAULT_TABLE.items():
        assert (counts[key], counts[(*key, "broken")], counts[(*key, "degraded")]) == (
            builds,
            broken,
            degraded,
        )


def test_the_census_signals_equal_the_records_that_replay_reads():
    rows = census()
    held = [r for r in rows if r["set"] == "phones_held_out"]
    gpus = [r for r in rows if r["set"] in ("gpus_threshold", "gpus_held_out")]
    first = [r for r in rows if r["set"] == "phones_threshold"]
    records = _read("phone_held_out.json")["rows"]
    assert [r["signals"]["cosine_2"] for r in held] == [r["phi_s2_H"] for r in records]
    assert [r["label"] for r in held] == [LABEL[r["label"]] for r in records]
    gpu = [r for r in _read("gpu_builds.json")["rows"] if r.get("verdict")]
    assert [r["signals"]["cosine_2"] for r in gpus] == [r["cos_l2"] for r in gpu]
    builds = _read("phone_first_set.json")["builds"]
    assert [r["signals"]["output_agreement_2"] for r in first] == pytest.approx(
        [1 - b["scores"]["pred_agree_s2"] for b in builds], abs=1e-12
    )


def test_each_label_follows_from_the_accuracy_ratio():
    for r in census():
        q = r["accuracy_ratio"]
        assert r["label"] == ("correct" if q >= 0.95 else "broken" if q < 0.5 else "degraded"), r


def test_the_signals_hold_no_field_that_gives_the_label():
    allowed = {
        "cosine_1",
        "cosine_2",
        "output_agreement_1",
        "output_agreement_2",
        "projected_distance_8",
    }
    assert set().union(*(r["signals"] for r in census())) == allowed


def test_the_census_script_keeps_the_rows_that_groups_contributed(tmp_path):
    import importlib.util
    import json

    path = Path(__file__).parents[1] / "scripts" / "build_census.py"
    spec = importlib.util.spec_from_file_location("build_census", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mine = {"set": "phones_threshold", "label": "correct", "signals": {}}
    contributed = {**mine, "set": "qnn_2_51", "source": "issue 12"}
    file = tmp_path / "census.json"
    file.write_text(json.dumps({"rows": [mine, contributed]}))
    assert module.contributed_rows(file) == [contributed]
    assert module.contributed_rows(tmp_path / "missing.json") == []
