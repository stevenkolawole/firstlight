"""Price a run from the energy of one iteration, and read the accuracy within a latency budget.

The cost rule: a run with a mean of n iterations per input and accuracy acc(n) costs
n * e / acc(n) per correct answer on a device whose iteration costs e. The budget read: within a
budget, a device runs as many iterations as fit at its time per iteration, and a correct build is
as accurate as the host after that many iterations. ``replay_cost`` and ``replay_budget`` apply
both to the paper's records in ``firstlight/data/pricing.json``.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent / "data" / "pricing.json"


def cost_per_correct(iterations: float, energy: float, accuracy: float) -> float:
    """Return the energy per correct answer of a run, in the unit of ``energy``.

    Parameters
    ----------
    iterations : float
        The mean number of iterations per input.
    energy : float
        The energy of one iteration on the device.
    accuracy : float
        The share of inputs answered correctly, above 0.
    """
    if accuracy <= 0:
        raise ValueError("A run with no correct answer has no energy per correct answer.")
    return iterations * energy / accuracy


def within_budget(
    curve: Sequence[float] | Mapping[int, float], ms_per_iteration: float, budget_ms: float
) -> tuple[int, float]:
    """Return the iterations that fit in the budget and the host's accuracy after them.

    Parameters
    ----------
    curve : sequence of float, or mapping of int to float
        The host's accuracy after each iteration: a sequence starts at iteration 1 (as
        ``host_run`` gives it); a mapping may skip iterations.
    ms_per_iteration : float
        The measured time of one iteration on the device, in ms.
    budget_ms : float
        The latency budget, in ms.

    Returns
    -------
    tuple[int, float]
        The iterations that the device runs, at most the curve's last recorded iteration, and the
        accuracy after the last recorded iteration not above that count. (0, 0.0) when no
        iteration fits.
    """
    if ms_per_iteration <= 0:
        raise ValueError("The time per iteration must be above 0.")
    points = dict(enumerate(curve, start=1)) if not isinstance(curve, Mapping) else dict(curve)
    points = {int(k): float(v) for k, v in points.items()}
    n = min(int(budget_ms // ms_per_iteration), max(points))
    done = [k for k in points if k <= n]
    if not done:
        return 0, 0.0
    return n, points[max(done)]


@dataclass(frozen=True)
class CostReplay:
    """The cost rule and the FLOP estimate on the paper's runs.

    Attributes
    ----------
    median_error : dict[str, float]
        For each device, the median of |measured / predicted - 1| over its runs.
    runs : dict[str, int]
        For each device, the number of runs.
    flop_low, flop_high : float
        The smallest and largest ratio of measured energy to the FLOP estimate, over the
        configurations that have runs.
    flop_runs : int
        The runs whose configuration has a FLOP estimate.
    """

    median_error: dict[str, float]
    runs: dict[str, int]
    flop_low: float
    flop_high: float
    flop_runs: int


def _read() -> dict:
    return json.loads(DATA.read_text())


def _flop_ratio(f: dict) -> float:
    """Return measured over FLOP-estimated energy: FLOPs / peak throughput x rated power."""
    if "measured_over_estimate" in f:
        return f["measured_over_estimate"]
    estimate_mj = f["GFLOP_per_step"] / f["peak_TFLOPS"] * f["rated_W"]
    return f["measured_mJ_per_step"] / estimate_mj


def replay_cost() -> CostReplay:
    """Predict every recorded run from the energy of an iteration in its anchor run.

    Returns
    -------
    CostReplay
        The median error per device and the range of the FLOP estimate's shortfall.
    """
    cost = _read()["cost"]
    errors: dict[str, list[float]] = {}
    ratios = []
    for r in cost["runs"]:
        e = cost["anchors"][r["anchor"]]["mJ_per_step"] / 1000
        predicted = cost_per_correct(r["mean_steps"], e, r["acc"])
        errors.setdefault(r["device"], []).append(abs(r["J_per_correct"] / predicted - 1))
        if r["config"] in cost["flops"]:
            ratios.append(_flop_ratio(cost["flops"][r["config"]]))
    return CostReplay(
        median_error={d: statistics.median(v) for d, v in errors.items()},
        runs={d: len(v) for d, v in errors.items()},
        flop_low=min(ratios),
        flop_high=max(ratios),
        flop_runs=len(ratios),
    )


def replay_budget(budget_ms: float) -> list[tuple[str, float, int, float]]:
    """Return (device, ms per iteration, iterations, accuracy) for each recorded device.

    The host curve is the paper's Sudoku-MLP fp32 curve; the times are the measured ones.
    """
    b = _read()["budget"]
    curve = {int(k): v for k, v in b["host_curve"].items()}
    out = []
    for d in b["devices"]:
        n, acc = within_budget(curve, d["ms_per_iteration"], budget_ms)
        out.append((d["device"], d["ms_per_iteration"], n, acc))
    return out


def print_replay(budgets_ms: Sequence[float] = (100.0, 1000.0)) -> None:
    """Print the cost rule's median error per device, the FLOP shortfall and the budget reads."""
    cost = replay_cost()
    for device, err in cost.median_error.items():
        print(f"cost rule, {device}: median error {100 * err:.1f}% over {cost.runs[device]} runs")
    print(
        f"FLOP estimate: measured energy is {cost.flop_low:.1f}x to {cost.flop_high:.0f}x the "
        f"estimate over {cost.flop_runs} runs"
    )
    for budget in budgets_ms:
        rows = replay_budget(budget)
        acc = [100 * a for *_, a in rows]
        print(
            f"within {budget:g} ms: Sudoku-MLP solves {min(acc):.0f}% to {max(acc):.0f}% "
            f"on {len(rows)} devices"
        )
