"""Write a FirstLight spec of the paper's Sudoku-MLP graph for `firstlight energy`.

    python plan/experiments/sudoku_mlp_spec.py GRAPH ASSETS OUT

GRAPH is the graph that the paper's L40S energy runs built (EdgeTRM e1_energy.py,
`stepc_dyn_H3.onnx`: one supervision step, 3 cycles of z_H, batch axis B). Its batch axis is
fixed at 1 here, since the paper built it with a batch-1 profile and FirstLight builds no
profile. ASSETS holds the paper's `init.npz` (start states and the puzzle embedding) and
`puzzles_0_100.npz` (EdgeTRM edge/assets/sudoku_mlp). OUT gets spec.json, step_b1.onnx,
start.npz and inputs.npz for the 100 puzzles. The script then runs 16 steps of 5 puzzles on ONNX
Runtime and prints how many it solves, to show that the start and the graph belong together.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx


def main(graph: Path, assets: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = onnx.load(graph)
    for value in model.graph.input:
        dim = value.type.tensor_type.shape.dim[0]
        dim.Clear()
        dim.dim_value = 1
    onnx.save(model, out / "step_b1.onnx")
    init, puzzles = np.load(assets / "init.npz"), np.load(assets / "puzzles_0_100.npz")
    seq = int(init["seq_len"]) + int(init["plen"])
    start = {
        s: np.broadcast_to(init[k], (1, seq, 512)).copy()
        for s, k in (("z_H", "zH0"), ("z_L", "zL0"))
    }
    np.savez(out / "start.npz", **start)
    n = len(puzzles["inputs"])
    inputs = {
        "inputs": puzzles["inputs"][:, None].astype(np.int32),
        "puzzle_embedding": np.repeat(init["emb"][None], n, axis=0).astype(np.float32),
    }
    np.savez(out / "inputs.npz", **inputs)
    spec = {
        "graph": "step_b1.onnx", "states": ["z_H", "z_L"], "inputs": ["inputs", "puzzle_embedding"],
        "check_state": "z_H", "start": "start.npz", "halt": "q_halt", "limit": 16,
    }  # fmt: skip
    (out / "spec.json").write_text(json.dumps(spec, indent=1))

    import onnxruntime as ort

    session = ort.InferenceSession(str(out / "step_b1.onnx"), providers=["CPUExecutionProvider"])
    solved = 0
    for i in range(5):
        state = dict(start)
        for _ in range(16):
            feed = {
                **state,
                "inputs": inputs["inputs"][i],
                "puzzle_embedding": inputs["puzzle_embedding"][i],
            }
            z_h, z_l, logits = session.run(["z_H_out", "z_L_out", "logits"], feed)
            state = {"z_H": z_h, "z_L": z_l}
        solved += int((logits[0].argmax(-1) == puzzles["labels"][i]).all())
    print(f"spec {out / 'spec.json'}: {n} puzzles; fp32 on ONNX Runtime solves {solved} of 5")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:4]))
