"""Test the cost rule and the budget read against the paper's numbers."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from firstlight.__main__ import main
from firstlight.price import cost_per_correct, replay_budget, replay_cost, within_budget

TARGETS = {
    t["id"]: t
    for t in yaml.safe_load((Path(__file__).parents[1] / "plan" / "targets.yaml").read_text())[
        "targets"
    ]
}


def test_the_cost_rule_replays_the_paper_median_errors():
    target = TARGETS["cost_rule_error"]["value"]
    cost = replay_cost()
    assert cost.runs == {"agx": 18, "l40s": 135, "nano": 58}
    # characterization.tex: 0.5% on the Jetson AGX, 1.7% on the L40S, at most 8% on any device.
    assert round(cost.median_error["agx"], 3) == target["agx_median"]
    assert round(cost.median_error["l40s"], 3) == 0.017
    assert max(cost.median_error.values()) <= target["max_median"]
    assert round(max(cost.median_error.values()), 2) == target["max_median"]


def test_flop_estimates_miss_by_up_to_97x():
    # characterization.tex and the caption of Figure cost_prediction: up to 97x.
    cost = replay_cost()
    assert round(cost.flop_high) == 97
    assert cost.flop_low > 1  # the estimate falls short for every model and runtime


def test_the_budget_read_gives_the_paper_examples():
    # Figure budget_devices: within 100 ms, 53-78% on 18 devices and at most 2% on 13 others.
    within_100 = [round(100 * acc) for *_, acc in replay_budget(100)]
    assert sum(53 <= a <= 78 for a in within_100) == 18
    assert sum(a <= 2 for a in within_100) == 13
    # characterization.tex: within 1 s, 2% to 78%; the Raspberry Pi 4 runs only two iterations,
    # and the Jetson AGX reaches the host's final accuracy.
    rows = {d: (n, acc) for d, _, n, acc in replay_budget(1000)}
    accs = [acc for _, acc in rows.values()]
    assert (min(accs), max(accs)) == (0.02, 0.78)
    assert rows["Raspberry Pi 4 (ONNX Runtime fp32)"] == (2, 0.02)
    assert rows["Jetson AGX Xavier (TensorRT fp16)"] == (48, 0.78)


def test_within_budget_counts_iterations_that_fit():
    curve = [0.1, 0.5, 0.8]
    assert within_budget(curve, 30.0, 100.0) == (3, 0.8)  # capped at the last iteration
    assert within_budget(curve, 40.0, 100.0) == (2, 0.5)
    assert within_budget(curve, 150.0, 100.0) == (0, 0.0)
    # A sparse curve gives the accuracy after the last recorded iteration that fits.
    assert within_budget({10: 0.0, 20: 0.3, 30: 0.6}, 4.0, 100.0) == (25, 0.3)
    assert within_budget({10: 0.0, 20: 0.3}, 20.0, 100.0) == (5, 0.0)
    with pytest.raises(ValueError):
        within_budget(curve, 0.0, 100.0)


def test_cost_per_correct_is_iterations_times_energy_over_accuracy():
    assert cost_per_correct(10, 0.2, 0.5) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        cost_per_correct(10, 0.2, 0.0)


def test_replay_pricing_prints_the_numbers(capsys):
    assert main(["replay", "pricing"]) == 0
    out = capsys.readouterr().out
    assert "cost rule, agx: median error 0.5% over 18 runs" in out
    assert "1.5x to 97x" in out
    assert "within 1000 ms: Sudoku-MLP solves 2% to 78% on 36 devices" in out
