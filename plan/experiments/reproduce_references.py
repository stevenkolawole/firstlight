"""Run host_run on a research graph and compare it with the research reference of that graph.

    python plan/experiments/reproduce_references.py sudoku_attn [N]
    python plan/experiments/reproduce_references.py deepthinking [N]

Sudoku: 16 calls of the one-cycle graph `h1_exports_unused/<model>/stepc_H1_op13.onnx` from
the initial state in `edge/assets/<model>/init.npz`. The research reference
`edge/assets/<model>/host_fp32.npz` (answers and halting output after each of 16 iterations,
the hidden state after iteration 16) is an ONNX Runtime run of that graph (3 puzzles: 0 cells
differ for sudoku_attn; the three-cycle graph beside it differs in 577 cells). DeepThinking:
300 iterations of `edge/assets/dt_mazes/dt_step_fold.onnx`; the research reference
`host_fp32.npz` is a PyTorch run (`edge/export_dt.py`): whether each maze is solved after each
iteration, and the masked answers after iterations 30, 100 and 300. The output is one JSON line.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx

from firstlight import Reference, Spec, cosine, host_run

EDGE = Path.home() / "workspace/emnlp-26/EdgeTRM"


def sudoku(model: str, n: int, folder: Path) -> dict:
    assets = EDGE / "edge/assets" / model
    init, puzzles = np.load(assets / "init.npz"), np.load(assets / "puzzles_0_100.npz")
    research = np.load(assets / "host_fp32.npz")
    seq = int(init["seq_len"]) + int(init["plen"])
    np.savez(
        folder / "start.npz",
        **{
            s: np.broadcast_to(init[k], (1, seq, 512)).copy()
            for s, k in (("z_H", "zH0"), ("z_L", "zL0"))
        },
    )
    spec = {
        "graph": str(EDGE / "h1_exports_unused" / model / "stepc_H1_op13.onnx"),
        "states": ["z_H", "z_L"], "inputs": ["inputs", "puzzle_embedding"], "check_state": "z_H",
        "start": "start.npz", "halt": "q_halt", "limit": 16,
    }  # fmt: skip
    (folder / "spec.json").write_text(json.dumps(spec))
    inputs = {
        "inputs": puzzles["inputs"][:n, None].astype(np.int32),
        "puzzle_embedding": np.repeat(init["emb"][None], n, axis=0),
    }
    ref, out = run(Spec.load(folder / "spec.json"), inputs, puzzles["labels"][:n], folder)
    return out | {
        "predictions_differing_cells": int((ref.predictions != research["preds"][:, :n]).sum()),
        "predictions_cells": int(research["preds"][:, :n].size),
        "halt_largest_difference": float(np.abs(ref.halt - research["q"][:, :n]).max()),
        "accuracy_research_last": float(
            (research["preds"][-1, :n] == puzzles["labels"][:n]).all(-1).mean()
        ),
    }


def deepthinking(n: int, folder: Path) -> dict:
    assets = EDGE / "edge/assets/dt_mazes"
    first = onnx.load(assets / "dt_proj_fold.onnx")
    for node in first.graph.node:
        node.output[:] = ["h" if o == "h0" else o for o in node.output]
    first.graph.output[0].name = "h"
    onnx.save(first, folder / "first.onnx")
    spec = {
        "graph": str(assets / "dt_step_fold.onnx"), "states": ["h"], "inputs": ["x"],
        "check_state": "h", "start": "first.onnx", "halt": None, "limit": 300, "classes_axis": 1,
    }  # fmt: skip
    (folder / "spec.json").write_text(json.dumps(spec))
    mazes, research = np.load(assets / "mazes33_0_50.npz"), np.load(assets / "host_fp32.npz")
    x = mazes["inputs"][:n].astype(np.float32)
    mask = x.max(1) > 0
    answers = np.where(mask, mazes["labels"][:n].astype(np.int64), -1)
    ref, out = run(Spec.load(folder / "spec.json"), {"x": x[:, None]}, answers, folder)
    keep = [int(k) for k in research["keep"]]
    masked = ref.predictions[[k - 1 for k in keep]] * mask[None]
    want = research["correct"][:n].mean(0)
    return out | {
        "accuracy_research_last": float(want[-1]),
        "accuracy_iterations_differing": int((np.abs(ref.accuracy - want) > 1e-9).sum()),
        "masked_predictions_differing_cells": int((masked != research["preds"][:, :n]).sum()),
        "masked_predictions_cells": int(masked.size),
        "kept_iterations": keep,
    }


def run(spec: Spec, inputs: dict, answers: np.ndarray, folder: Path) -> tuple[Reference, dict]:
    """Run the host, save the reference, load it back, and give the facts of the run."""
    t = time.time()
    ref = host_run(spec, inputs, answers)
    seconds = time.time() - t
    ref.save(folder / "reference.npz", spec)
    back = Reference.load(folder / "reference.npz", spec)
    return ref, {
        "inputs": len(answers),
        "seconds": round(seconds, 1),
        "accuracy_last": float(ref.accuracy[-1]),
        "saved_and_loaded_cosine_iteration_2": cosine(back.states[1], ref.states[1]),
    }


if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None
    with tempfile.TemporaryDirectory() as d:
        if name == "deepthinking":
            result = deepthinking(n or 50, Path(d))
        else:
            result = sudoku(name, n or 100, Path(d))
    print(json.dumps({"model": name, **result}))
