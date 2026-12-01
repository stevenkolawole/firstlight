"""s25_maze_check: the recorded S25 Maze w8a8rope16 build (acct3 compile jp1nk97kg), 2 iterations.

A research record, not a user path: it reads the research tree (~/workspace/emnlp-26/EdgeTRM). The user
path is `firstlight device ... --compile-job jp1nk97kg` in docs/device.md.

    python plan/experiments/s25_maze_check.py host     # fp32 host run of stepc_H1.onnx, 2 iterations, 50 mazes
    python plan/experiments/s25_maze_check.py device   # 2 inference jobs on the Galaxy S25 (QAIHUB_CLIENT_INI=acct3)
    python plan/experiments/s25_maze_check.py check    # cosine after iterations 1 and 2, verdict at 0.8207
"""

import json
import sys
from pathlib import Path

import numpy as np

from firstlight import Spec, cosine, host_run
from firstlight.aihub import device_run

HERE = Path(__file__).parent
EDGE = Path.home() / "workspace/emnlp-26/EdgeTRM"
MAZE = EDGE / "edge/assets/maze"
GRAPH = EDGE / "h1_exports_unused/maze/stepc_H1.onnx"


def setup():
    init, mazes = np.load(MAZE / "init.npz"), np.load(MAZE / "puzzles_0_50.npz")
    seq = int(init["seq_len"]) + int(init["plen"])
    start = {k: np.broadcast_to(init[k + "0"], (1, seq, 512)).copy() for k in ("zH", "zL")}
    np.savez(HERE / "start.npz", z_H=start["zH"], z_L=start["zL"])
    spec = {"graph": str(GRAPH), "states": ["z_H", "z_L"], "inputs": ["inputs", "puzzle_embedding"],
            "check_state": "z_H", "start": "start.npz", "halt": "q_halt", "limit": 2}
    (HERE / "spec.json").write_text(json.dumps(spec))
    n = len(mazes["inputs"])
    inputs = {"inputs": mazes["inputs"][:, None].astype(np.int32),
              "puzzle_embedding": np.repeat(init["emb"][None], n, axis=0).astype(np.float32)}
    return Spec.load(HERE / "spec.json"), inputs


stage = sys.argv[1]
spec, inputs = setup()
if stage == "host":
    ref = host_run(spec, inputs)
    np.savez(HERE / "host.npz", states=ref.states, predictions=ref.predictions)
    print("host states", ref.states.shape)
elif stage == "device":
    r = device_run(spec, GRAPH, "Samsung Galaxy S25", inputs, HERE / "s25_maze.npz", "qnn",
                   compile_job="jp1nk97kg")
    print("jobs", r.job_ids, "qairt", r.toolchain_version, "ms", r.ms_per_iteration)
else:
    h, d = np.load(HERE / "host.npz"), np.load(HERE / "s25_maze.npz")
    c1 = cosine(d["iteration_1"], h["states"][0])
    c2 = cosine(d["iteration_2"], h["states"][1])
    agree = float((d["predictions"][1] == h["predictions"][1]).mean())
    print(f"cosine iteration 1 {c1:.4f}  iteration 2 {c2:.4f}  verdict at 0.8207: "
          f"{'pass' if c2 >= 0.8207 else 'fail'}  output agreement {agree:.4f}")
