"""Write a tiny looped model, h_out = tanh(W h + U x), as a one-iteration graph with two builds.

Run from this folder: ``python make_example.py``. Torch is needed only for this script.
"""

import json
from pathlib import Path

import numpy as np
import torch


class Step(torch.nn.Module):
    """One iteration: the hidden state h of 16 values, the task input x of 8 values."""

    def __init__(self) -> None:
        super().__init__()
        self.W = torch.nn.Parameter(torch.randn(16, 16) * 0.4)
        self.U = torch.nn.Parameter(torch.randn(16, 8) * 0.4)
        self.R = torch.nn.Parameter(torch.randn(4, 16))

    def forward(self, h, x):
        h_out = torch.tanh(h @ self.W.T + x @ self.U.T)
        return h_out, h_out @ self.R.T


def export(model: Step, path: str) -> None:
    # The graph runs one input at a time, so h and x have a batch axis of 1.
    h, x = torch.zeros(1, 16), torch.zeros(1, 8)
    names = {"input_names": ["h", "x"], "output_names": ["h_out", "logits"]}
    torch.onnx.export(model, (h, x), path, dynamo=False, **names)


torch.manual_seed(0)
Path("builds").mkdir(exist_ok=True)
model = Step().eval()
export(model, "step.onnx")
fp16 = Step().eval()
fp16.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
export(fp16, "builds/fp16_weights.onnx")
negated = Step().eval()
negated.load_state_dict({k: v if k == "R" else -v for k, v in model.state_dict().items()})
export(negated, "builds/negated_weights.onnx")
x = np.random.default_rng(0).normal(size=(10, 1, 8)).astype(np.float32)
np.savez("inputs.npz", x=x)
np.savez("start.npz", h=np.zeros((1, 16), np.float32))
spec = {"graph": "step.onnx", "states": ["h"], "inputs": ["x"], "check_state": "h",
        "start": "start.npz", "halt": None, "limit": 2}
with open("spec.json", "w") as f:
    f.write(json.dumps(spec, indent=1) + "\n")
