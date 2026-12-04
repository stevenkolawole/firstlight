"""Write firstlight/data/build_census.json: the label and signals of each of the 280 builds.

A port of builds() in EdgeTTC_MLSys/scripts/fault_census.py (the paper's census table) that keeps,
for each build, its label, its accuracy ratio and the label-free signals of the check table.
It writes no hidden state, no host path and no account name. A row with a ``source`` field was
contributed through an issue and a pull request (CONTRIBUTING.md); the script keeps those rows
and rebuilds the others.

Run: python scripts/build_census.py ~/workspace/emnlp-26/EdgeTRM
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter
from pathlib import Path

OUT = Path(__file__).parents[1] / "firstlight" / "data" / "build_census.json"
LABEL = {"PASS": "correct", "WARN": "degraded", "FAIL": "broken"}
BOARD = {
    "agx": ("Jetson AGX Xavier", "TensorRT"),
    "nano-a": ("Jetson Nano", "TensorRT"),
    "nano-b": ("Jetson Nano", "TensorRT"),
    "pi-a": ("Raspberry Pi 4", "ONNX Runtime"),
}
TASKS = ["sudoku_mlp", "sudoku_attn", "hrm_sudoku", "maze"]


def verdict(acc: float, ref: float) -> str:
    """Return the paper's label of a build from its accuracy and the accuracy of its reference."""
    q = acc / ref if ref else 0.0
    return "correct" if q >= 0.95 else ("broken" if q < 0.5 else "degraded")


def contributed_rows(path: Path) -> list[dict]:
    """Return the rows of a census file that have a ``source`` field, or none if it is missing."""
    if not path.exists():
        return []
    return [r for r in json.loads(path.read_text())["rows"] if "source" in r]


def row(set_, device, toolchain, model, precision, label, ratio, reference, signals):
    return {
        "set": set_,
        "device": device,
        "toolchain": toolchain,
        "model": model,
        "precision": precision,
        "label": label,
        "accuracy_ratio": ratio,
        "reference": reference,
        "signals": signals,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("edgetrm", type=Path, help="The EdgeTRM folder of the research records.")
    res = p.parse_args().edgetrm / "results"
    edge = p.parse_args().edgetrm / "edge" / "results"
    rows = []

    first = json.loads((res / "devices" / "build_check_baselines.json").read_text())["builds"]
    for b in first:
        task, prec, *device = b["name"].split()
        s = b["scores"]
        # The first set stores 1 - cosine and 1 - output agreement.
        signals = {
            "cosine_1": 1 - s["cosdist_fp32_s1"],
            "cosine_2": 1 - s["cosdist_fp32_s2"],
            "output_agreement_1": 1 - s["pred_agree_s1"],
            "output_agreement_2": 1 - s["pred_agree_s2"],
            "projected_distance_8": s["difr_k8_rel_s8"],
        }
        rows.append(
            row(
                "phones_threshold",
                " ".join(device[:-1]),
                "QNN",
                task,
                prec,
                LABEL[b["label"]],
                b["exact_ratio_s8"],
                "host fp32",
                signals,
            )
        )
    held = json.loads((res / "devices" / "fault_chains" / "fault_chains_scored.json").read_text())
    for r in held["rows"]:
        signals = {
            "cosine_2": r["phi_s2_H"],
            "output_agreement_1": r["pred_agree_s1"],
            "output_agreement_2": r["pred_agree_s2"],
            "projected_distance_8": r["difr_k8_rel_s8"],
        }
        rows.append(
            row(
                "phones_held_out",
                r["device"],
                "QNN",
                r["task"],
                r["prec"],
                LABEL[r["label"]],
                r["exact_ratio_s8"],
                "host fp32",
                signals,
            )
        )
    for r in json.loads((res / "trt_faults" / "summary.json").read_text())["rows"]:
        if "acc_final" not in r:
            continue
        label = verdict(r["acc_final"], r["host_acc_final"])
        assert label == LABEL[r["verdict"]], r
        signals = {
            "cosine_1": r["cos_l1"],
            "cosine_2": r["cos_l2"],
            "output_agreement_2": r["agree_loop2"],
        }
        rows.append(
            row(
                "gpus_threshold" if r["gpu"] == "l40s" else "gpus_held_out",
                r["gpu"].upper(),
                "TensorRT",
                r["model"],
                r["build"],
                label,
                r["acc_final"] / r["host_acc_final"] if r["host_acc_final"] else 0.0,
                "host fp32",
                signals,
            )
        )

    # load_gates() of the paper's energy_records.py: accuracy of each board build at iteration 16.
    gates = []
    for f in sorted(glob.glob(os.path.join(edge, "*", "*gate.json"))):
        d = json.load(open(f))
        eps = (d.get("check") or {}).get("exact_per_step") or []
        acc = eps[-1] if eps else (d.get("record") or {}).get("exact")
        m = d["meta"]
        gates.append((m["board"], m["task"], m["precision"], acc))
    # As in the paper: a later fp32 record of the same board and model replaces an earlier one.
    ref = {(b, t): a for b, t, pr, a in gates if pr == "fp32" and a is not None}
    for b, t, pr, a in gates:
        if b in BOARD and pr != "fp32" and a is not None and (b, t) in ref:
            device, toolchain = BOARD[b]
            rows.append(
                row(
                    "census_only",
                    device,
                    toolchain,
                    t,
                    pr,
                    verdict(a, ref[(b, t)]),
                    a / ref[(b, t)],
                    "board fp32",
                    {},
                )
            )
    best = {t: max(a for (_, tt), a in ref.items() if tt == t) for (_, t) in ref}
    for t in TASKS:
        d = json.loads((edge / "p4d-cpu" / f"{t}_int8qdq_check.json").read_text())
        if t in best:
            a = d["check"]["exact_per_step"][-1]
            rows.append(
                row(
                    "census_only",
                    "server CPU",
                    "ONNX Runtime",
                    t,
                    "int8qdq",
                    verdict(a, best[t]),
                    a / best[t],
                    "best board fp32",
                    {},
                )
            )

    counts = Counter(r["label"] for r in rows)
    assert len(rows) == 280 and counts["broken"] == 94, (len(rows), counts)
    contributed = contributed_rows(OUT)
    rows += contributed
    OUT.write_text(
        json.dumps(
            {
                "description": "The label and the label-free signals of each build of the "
                "paper's census (Intelligence per Iteration, Table tab:faults), then the rows "
                "that groups contributed. Written by scripts/build_census.py from the research "
                "records; docs/dataset.md gives the schema.",
                "rule": "label from accuracy_ratio, the build's accuracy at the last iteration "
                "over its reference's: correct >= 0.95, broken < 0.5, degraded between",
                "rows": rows,
            },
            indent=1,
        )
        + "\n"
    )
    print(
        f"wrote {OUT}: {len(rows) - len(contributed)} builds of the paper, "
        f"{counts['broken']} broken, and {len(contributed)} contributed"
    )


if __name__ == "__main__":
    main()
