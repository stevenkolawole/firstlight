"""Recompute each build's iteration-2 cosine from the extracted states; compare with the record.

Reads the states that extract_states.py wrote under RAW and the scored records in firstlight/data.
Prints one line per set: builds matched, the largest difference from the recorded cosine, the
builds with no state file, and the check's misses at the recorded thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from firstlight import calibrate, check, cosine  # noqa: E402

LABEL = {"PASS": "correct", "WARN": "degraded", "FAIL": "broken"}
GPU_HOST = {
    "dt_maze33": ("shared/dt_maze33/host_fp32_n100_L300.npz", ["thought"]),
    "mdeq_small": ("shared/mdeq_small/host_fp32_n200_L16.npz", ["z0", "z1", "z2", "z3"]),
}


def iteration_two(path: Path, keys: list[str]) -> np.ndarray:
    """Return the iteration-2 state of a file, with the named arrays joined per input."""
    z = np.load(path)
    return np.concatenate([z[k][1].reshape(z[k].shape[1], -1) for k in keys], axis=1)


def phones(raw: Path) -> list[tuple[float, float | None, str]]:
    """Return (recorded, recomputed, label) for each held-out phone build."""
    rows = json.loads((REPO / "firstlight/data/phone_held_out.json").read_text())["rows"]
    out = []
    for r in rows:
        dev = raw / "aihub_faults" / r["task"] / f"dev_{r['tag']}.npz"
        host = raw / "aihub_faults" / r["task"] / "host_fp32_n8.npz"
        got = None
        if dev.exists() and host.exists():
            got = cosine(iteration_two(dev, ["zH_steps"]), iteration_two(host, ["zH"]))
        out.append((r["phi_s2_H"], got, LABEL[r["label"]]))
    return out


def gpus(raw: Path, gpu: str, source: str) -> list[tuple[float, float | None, str]]:
    """Return (recorded, recomputed, label) for each labelled build on one GPU from one script.

    The builds of `trt_gate` keep their states in one folder per model, with no GPU in the path.
    """
    rows = json.loads((REPO / "firstlight/data/gpu_builds.json").read_text())["rows"]
    out = []
    for r in rows:
        if r["gpu"] != gpu or not r.get("verdict") or r["source"] != source:
            continue
        if source == "trt_gate":
            work = raw / "trt_gate" / "work" / r["model"]
            host, keys = work / "host_fp32_n8.npz", ["zH"]
        else:
            work = raw / "trt_faults" / "work" / gpu / r["model"]
            host_file, keys = GPU_HOST.get(
                r["model"], (f"work/{gpu}/{r['model']}/host_fp32_n8.npz", ["zH"])
            )
            host = raw / "trt_faults" / host_file
        dev = work / f"carry_{r['build']}.npz"
        got = None
        if dev.exists() and host.exists():
            dev_keys = keys if r["model"] in GPU_HOST else ["z_H"]
            got = cosine(iteration_two(dev, dev_keys), iteration_two(host, keys))
        out.append((r["cos_l2"], got, LABEL[r["verdict"]]))
    return out


def report(name: str, rows: list[tuple[float, float | None, str]], threshold: float | None) -> None:
    """Print the match with the records and, with a threshold, the check's misses."""
    done = [(rec, got, lab) for rec, got, lab in rows if got is not None]
    diff = max((abs(rec - got) for rec, got, _ in done), default=float("nan"))
    line = f"{name}: {len(done)}/{len(rows)} recomputed, largest difference {diff:.2e}"
    if threshold is not None and done:
        missed = sum(check(g, threshold).passed for _, g, lab in done if lab == "broken")
        flagged = sum(not check(g, threshold).passed for _, g, lab in done if lab == "correct")
        line += f", broken missed {missed}, correct flagged {flagged}"
    print(line, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    a = p.parse_args()
    sets = {(g, s): gpus(a.raw, g, s) for g in ("l40s", "a100") for s in ("trt_faults", "trt_gate")}
    l40s = sets["l40s", "trt_faults"] + sets["l40s", "trt_gate"]
    done = [(g, lab) for _, g, lab in l40s if g is not None]
    gpu_threshold = calibrate(done) if any(lab == "correct" for _, lab in done) else None
    report("held-out phones", phones(a.raw), 0.8206705575659003)
    for (g, s), rows in sets.items():
        report(f"{g} {s}", rows, gpu_threshold)
    print(f"gpu threshold from recomputed l40s cosines: {gpu_threshold}")


if __name__ == "__main__":
    main()
