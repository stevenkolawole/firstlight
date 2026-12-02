"""s25_maze_repair: the recorded S25 Maze w8a8rope16 build (acct3 compile jp1nk97kg), then fp32 iterations.

A research record, not a user path: it reads the research tree (~/workspace/emnlp-26/EdgeTRM) for the labels and
the paper's chain record. The paper's protocol (EdgeTRM/tools/aihub_ctl.py, record e5_phone_ctl.json 'S25/maze'):
the device build runs at most 16 iterations; the halting head is read after iterations 6, 9, 12 and 15 and a maze
leaves when q_halt > 0; every maze then gets 6 precise iterations, and the paper's 88% is the accuracy after the
fifth. The paper ran the precise iterations on the phone (fp32 compile jgnzd4kmg, which the NPU runs in fp16); here
they run in fp32 under ONNX Runtime on the laptop CPU (4 threads).

    QAIHUB_CLIENT_INI=~/.qai_hub/acct3.ini python plan/experiments/s25_maze_repair.py device   # 14 new jobs
    python plan/experiments/s25_maze_repair.py finish                                          # laptop only

The first two inference jobs are those of the check run (examples/hrm_maze_s25/device/s25_w8a8rope16.jobs.json),
reused through a copy of that record. Run it with PYTHONPATH set to the repository, so the package of this tree is
imported.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from firstlight import Spec, repair
from firstlight.aihub import device_run

HERE = Path(__file__).parent
REPO = HERE.parents[1]
EXAMPLE = REPO / "examples/hrm_maze_s25"
WORK = HERE / "s25_maze_repair_work"  # device states, 190 MB each, not in git
EDGE = Path.home() / "workspace/emnlp-26/EdgeTRM"
RECORD = EDGE / "results/devices/ctl/maze/infer/ctl_w8a8rope16-fp32_Samsung_Galaxy_S25_acct3.readout.npz"
CAP, FIN, READS = 16, 6, (6, 9, 12, 15)
PAPER_FIN_CURVE = [0.04, 0.6, 0.78, 0.86, 0.88, 0.88]  # e5_phone_ctl.json 'S25/maze' fin_curve

spec = Spec.load(EXAMPLE / "spec.json")
with np.load(EXAMPLE / "inputs_50.npz") as z:
    inputs = {k: z[k] for k in z.files}
labels = np.load(EDGE / "edge/assets/maze/puzzles_0_50.npz")["labels"]


def run(iterations):
    """Device run of `iterations` iterations; its job record starts from the record of the longest run."""
    out = WORK / f"dev{iterations}.npz"
    record = WORK / f"dev{iterations}.jobs.json"
    if not record.exists():
        source = WORK / f"dev{CAP}.jobs.json"
        if not source.exists():
            source = EXAMPLE / "device/s25_w8a8rope16.jobs.json"
        shutil.copy(source, record)
    return device_run(spec, EXAMPLE / "step.onnx", "Samsung Galaxy S25", inputs, out, "qnn",
                      compile_job="jp1nk97kg", iterations=iterations)


def exits(halt):
    """The iteration after which each maze leaves: the first read with q_halt > 0, else the cap."""
    leave = np.full(halt.shape[1], CAP)
    for k in reversed(READS):
        leave[halt[k - 1] > 0] = k
    return leave


def solved(pred):
    return (pred == labels).all(-1)


stage = sys.argv[1]
WORK.mkdir(exist_ok=True)
if stage == "device":
    r = run(CAP)
    print("jobs", r.job_ids, "qairt", r.toolchain_version)
    print("ms", [round(m, 3) for m in r.ms_per_iteration])
    with np.load(WORK / f"dev{CAP}.npz") as z:
        leave = exits(z["halt"])
    for k in sorted(set(leave) - {CAP}):
        run(int(k))  # no new job: the states after iteration k, from the jobs of the 16-iteration run
    run(2)
    shutil.copy(WORK / f"dev{CAP}.jobs.json", HERE / "s25_maze_repair.jobs.json")
elif stage == "finish":
    paper = np.load(RECORD)
    with np.load(WORK / f"dev{CAP}.npz") as z:
        preds, halt = z["predictions"], z["halt"]
    leave = exits(halt)
    paper_leave = np.where(paper["fired_at"] >= 0, paper["fired_at"], CAP)
    running = paper["cheap_preds"].transpose(1, 0, 2) >= 0  # [iteration, maze, cell]: maze still on the device
    same = [float((preds[k] == paper["cheap_preds"][:, k])[running[k]].mean()) for k in range(CAP)]
    result = {
        "device_jobs": json.loads((WORK / f"dev{CAP}.jobs.json").read_text()),
        "exit_iteration_counts": {int(k): int(v) for k, v in zip(*np.unique(leave, return_counts=True))},
        "exit_same_as_paper": bool((leave == paper_leave).all()),
        "cells_same_as_paper_per_iteration": same,
        "device_solved_per_iteration": [int(solved(p).sum()) for p in preds],
        "halt_sign_same_as_paper": float(((halt.T > 0) == (paper["cheap_q"] > 0))[running[:, :, 0].T].mean()),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "device_jobs"}))
    if not result["exit_same_as_paper"]:
        sys.exit("the exit iterations differ from the paper's chain: stop, do not finish")
    starts = {}
    for k in sorted(set(leave)):
        with np.load(WORK / f"dev{k}.npz") as z:
            starts[int(k)] = {s: z[s] for s in spec.states}
    # The paper's protocol: each maze continues from the state after the iteration at which it left.
    states = {s: np.stack([starts[int(leave[i])][s][i] for i in range(len(leave))]) for s in spec.states}
    del starts
    readings = {"exit_rule": states}
    for k in (CAP, 2):
        with np.load(WORK / f"dev{k}.npz") as z:
            readings[f"all_from_iteration_{k}"] = {s: z[s] for s in spec.states}
    for name in list(readings):
        r = repair(spec, readings.pop(name), inputs, FIN, labels, threads=4)
        solved_k = [int(solved(p).sum()) for p in r.predictions]
        result[name] = {"solved_after_each_fp32_iteration": solved_k, "accuracy": [s / 50 for s in solved_k]}
        if name == "exit_rule":
            agree = [float((r.predictions[k] == paper["fin_preds"][:, k]).mean()) for k in range(FIN)]
            per_maze = [int((solved(r.predictions[k]) == solved(paper["fin_preds"][:, k])).sum()) for k in range(FIN)]
            result[name]["cells_same_as_paper_finish"] = agree
            result[name]["mazes_with_same_outcome_as_paper"] = per_maze
        print(name, solved_k, flush=True)
    result["paper_fin_curve"] = PAPER_FIN_CURVE
    (HERE / "s25_maze_repair.json").write_text(json.dumps(result, indent=1) + "\n")
