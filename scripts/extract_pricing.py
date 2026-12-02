"""Write firstlight/data/pricing.json from the paper's records.

The file holds the per-run numbers that the cost rule and the budget read of the paper need, and
no prediction: firstlight.price computes those. Run with the paper tree beside this repository:

    python3 scripts/extract_pricing.py ~/workspace/emnlp-26

Sources (relative to that folder):
- EdgeTRM/edge/results/energy_law.json: Jetson AGX and L40S runs, their anchors and FLOP inputs.
- EdgeTTC_MLSys/figures/w2_nano_law.json: Jetson Nano runs. Each anchor's energy per step is
  taken from the Nano record file whose fixed-count window gives the same value.
- EdgeTTC_MLSys/figures/w2_facts.json: the Nano measured-over-FLOP ratios, recorded rounded.
- EdgeTRM/results/devices/deadline_accuracy.json and
  EdgeTRM/edge/results/laptop/laptop_sudoku_mlp_H3_ort_fp32.json: the Sudoku-MLP host curve and
  the time per iteration of each device, as the paper's budget_devices_figure.py reads them.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "firstlight" / "data" / "pricing.json"


def nano_anchor(root: str, board: str, mode: str, task: str, e_j: float) -> tuple[float, str]:
    """Return the per-step energy (mJ) and the record file of the Nano anchor that matches e_j."""
    pattern = os.path.join(root, "EdgeTRM/edge/results", board, f"{board}_{task}_*_{mode}*.json")
    for f in sorted(glob.glob(pattern)):
        try:
            windows = json.load(open(f)).get("windows", {})
        except (ValueError, AttributeError):
            continue
        for name, w in windows.items():
            mj = (w.get("median_clean") or {}).get("mJ_per_step")
            if "fixed" in name and mj is not None and abs(mj / 1000 - e_j) < 1e-9:
                return mj, os.path.relpath(f, root)
    raise SystemExit(f"no Nano record matches {board} {mode} {task} at {e_j} J per step")


def main(root: str) -> None:
    edge = os.path.join(root, "EdgeTRM/edge/results")
    law = json.load(open(os.path.join(edge, "energy_law.json")))
    runs = {
        (r["board"], r["power_mode"], r["task"], r["prec"], r["B"], r["label"]): r
        for r in law["runs"]
    }

    anchors: dict[str, dict] = {}
    rows = []
    for x in law["law_rows"]:
        if x.get("finish"):
            continue
        a = runs[(x["board"], x["power_mode"], x["task"], x["prec"], x["B"], x["anchor"])]
        key = f"{x['board']}/{x['power_mode']}/{x['task']}/{x['prec']}/B{x['B']}/{x['anchor']}"
        anchors[key] = {"mJ_per_step": a["mJ_step"], "source": "EdgeTRM/" + a["src"]}
        rows.append(
            {
                "device": x["board"],
                "config": f"{x['board']}/{x['power_mode']}/{x['task']}/{x['prec']}/B{x['B']}",
                "run": x["run"],
                "anchor": key,
                "mean_steps": x["mean_steps"],
                "acc": x["acc"],
                "J_per_correct": x["J_solved_meas"],
                "source": "EdgeTRM/" + x["src"],
            }
        )
    nano_src = "EdgeTTC_MLSys/figures/w2_nano_law.json"
    for x in json.load(open(os.path.join(root, nano_src))):
        key = f"{x['board']}/{x['mode']}/{x['task']}/{x['anchor']}"
        if key not in anchors:
            mj, src = nano_anchor(
                root, x["board"], x["mode"], x["task"], x["pred"] * x["acc"] / x["steps"]
            )
            anchors[key] = {"mJ_per_step": mj, "source": src}
        rows.append(
            {
                "device": "nano",
                "config": f"nano/{x['mode']}/{x['task']}",
                "board": x["board"],
                "run": x["run"],
                "anchor": key,
                "mean_steps": x["steps"],
                "acc": x["acc"],
                "J_per_correct": x["meas"],
                "source": nano_src,
            }
        )

    flops = {}
    for f in law["flops"]:
        flops[f"{f['board']}/{f['power_mode']}/{f['task']}/{f['prec']}/B{f['B']}"] = {
            "GFLOP_per_step": f["GFLOP_step"],
            "peak_TFLOPS": f["peak_TFLOPS"],
            "rated_W": f["rated_W"],
            "measured_mJ_per_step": f["meas_mJ_step"],
            "source": "EdgeTRM/edge/results/energy_law.json (flops)",
        }
    facts = json.load(open(os.path.join(root, "EdgeTTC_MLSys/figures/w2_facts.json")))
    for k, v in facts.items():
        if k.startswith("flop_ratio/nano/"):
            _, _, mode, task = k.split("/")
            flops[f"nano/{mode}/{task}"] = {
                "measured_over_estimate": v,
                "source": f"EdgeTTC_MLSys/figures/w2_facts.json ({k}, rounded)",
            }

    dev = os.path.join(root, "EdgeTRM/results/devices/deadline_accuracy.json")
    series = json.load(open(dev))["series"]["sudoku_mlp/fp32"]
    curve = {int(k): v for k, v in series["host_curve"].items()}
    lap_src = "EdgeTRM/edge/results/laptop/laptop_sudoku_mlp_H3_ort_fp32.json"
    lap = json.load(open(os.path.join(root, lap_src)))
    # As budget_devices_figure.py (host_curve): the laptop's fp32 run calls 3 iterations at a
    # time, so its accuracy after call c extends the curve at iteration 3c, held in between.
    for call, acc in enumerate(lap["check"]["exact_per_step"], start=1):
        if 3 * call > max(curve):
            for it in range(max(curve) + 1, 3 * call + 1):
                curve[it] = acc if it == 3 * call else curve[it - 1]
    l40s = (
        min(
            r["ms_step"]
            for r in law["runs"]
            if r["board"] == "l40s"
            and r["task"] == "sudoku_mlp"
            and r["B"] == 1
            and r["cfg"] == "trt_fp16_b1_fixed"
        )
        / 3
    )
    devices = [
        {
            "device": "L40S GPU",
            "ms_per_iteration": l40s,
            "source": "EdgeTRM/edge/results/energy_law.json "
            "(runs, trt_fp16_b1_fixed, ms per step / 3)",
        }
    ]
    devices += [
        {
            "device": r["device"],
            "ms_per_iteration": r["ms_per_step"],
            "source": "EdgeTRM/results/devices/deadline_accuracy.json",
        }
        for r in series["devices"]
    ]

    used = {r["config"] for r in rows}
    flops = {k: v for k, v in flops.items() if k in used}
    out = {
        "description": (
            "Per-run numbers behind the paper's cost rule (Figure cost_prediction) and budget read "
            "(Figure budget_devices). Paths are relative to the paper's folder (emnlp-26). "
            "Written by scripts/extract_pricing.py. Energy runs record steps, calls of the "
            "board's graph; the rule n e / acc gives the same energy per correct answer in steps "
            "or iterations. For Sudoku-MLP a step is 3 iterations: its fp16 anchors give 127 mJ "
            "(Jetson AGX) and 119 mJ (L40S, TensorRT) per iteration, as the paper states. The 3 "
            "Jetson AGX runs that end with higher-precision iterations (finish) are left out, as "
            "the figure leaves them out. FLOP inputs are kept only for configurations with runs."
        ),
        "cost": {"anchors": anchors, "runs": rows, "flops": flops},
        "budget": {
            "task": "sudoku_mlp",
            "host_curve": {str(k): curve[k] for k in sorted(curve) if k >= 1},
            "host_curve_source": "EdgeTRM/results/devices/deadline_accuracy.json "
            f"(sudoku_mlp/fp32), then {lap_src}",
            "devices": devices,
        },
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"wrote {OUT}: {len(rows)} runs, {len(anchors)} anchors, {len(flops)} FLOP configs, "
        f"{len(devices)} devices, curve to iteration {max(curve)}"
    )


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/workspace/emnlp-26"))
