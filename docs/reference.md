# Model and command reference

What FirstLight reads and writes: the model spec, the export helper, the thresholds, the file
formats and the exit codes.

## Model spec

Place `spec.json` beside an ONNX graph that runs one iteration. The graph takes each state
and task input by name and returns each updated state as `<name>_out`. A build uses the same
names. Graph tensors have a batch axis of size 1. In `inputs.npz`, stack the examples along a
new first axis, before the graph's batch axis.

| Key | Value |
|---|---|
| `graph` | Path to the full-precision ONNX graph. |
| `states` | List of hidden-state tensor names. |
| `inputs` | List of task input names. These inputs stay fixed across iterations. |
| `check_state` | Name of the state compared with the reference. For HRM and TRM this is `z_H`. |
| `start` | An NPZ file with the initial state or an ONNX graph that computes it from the inputs. |
| `halt` | Optional output name. A value above zero stops that example. |
| `limit` | Optional maximum iteration count, at least 2. Required with `--answers`. |
| `classes_axis` | Class axis in the optional `logits` output. Defaults to `-1`. |
| `thresholds` | Written by `calibrate`. Holds `cosine`, optional `agreement`, source builds in `set_on`, and the toolchain and version when available. |

## Export from PyTorch

Install `.[export]` for PyTorch support. Return the updated state by name and, if available,
`logits` and the halting output. Pass representative tensors with batch size 1.

```python
import torch

import firstlight

weights = torch.randn(16, 16) * 0.4

def iteration(state, inputs):
    h = torch.tanh(state["h"] @ weights.T + inputs["x"])
    return {"h": h, "logits": h[:, :4]}

spec = firstlight.export(
    iteration, {"h": torch.zeros(1, 16)}, {"x": torch.randn(1, 16)}, "my_model", limit=10
)
```

The helper writes `step.onnx`, `start.npz`, and `spec.json`, then compares two PyTorch and ONNX
Runtime iterations. Pass `check_state` for a model with several state tensors. Pass a `start`
function to export an input-dependent initial state.

## Calibrate

Use known-good builds from the toolchain version you will check. Calibration writes thresholds
into the spec. It uses the lowest cosine and, when available for every build used, the lowest
output agreement after two iterations, rounded down to four decimal places.

| Where the build ran | Command |
|---|---|
| Device | `firstlight calibrate SPEC --states CORRECT_1.npz CORRECT_2.npz` |
| ONNX Runtime | `firstlight calibrate SPEC GOOD_1.onnx GOOD_2.onnx --answers ANSWERS.npz` |

With `--answers`, ONNX Runtime runs each build to measure accuracy. Calibration keeps builds
that reach at least 95% of the reference accuracy. With no answers, every supplied build is
treated as correct. Use at least 10 known-good builds and check additional builds held out from
calibration.

## Default thresholds

`check` uses `-t` first, then thresholds saved in the spec, then a default for the toolchain
release recorded in the device states. Use `--agreement` with `-t` to set an agreement cutoff.
When a spec and a run both record a toolchain and release, `check` rejects a mismatch.

| Toolchain | Release | Cosine | Output agreement | Evidence |
|---|---|---:|---:|---|
| QNN | QAIRT 2.45.0 | 0.8207 | 0.7998 | 65 correct phone builds |
| QNN | QAIRT 2.51.0 | 0.8207 | 0.7998 | Same cutoffs tested on 4 correct and 5 broken Galaxy S24/S25 builds |
| TensorRT | 10.13.3.9 | 0.8557 | 0.3850 | 29 correct L40S builds |

The QAIRT 2.51.0 run flagged a Sudoku-MLP build that passed on the S24 under 2.45.0 and solved
0 of 100 puzzles under 2.51.0. See `plan/experiments/qairt_251_threshold.md` for the nine builds.
For your own model, calibrate on the builds you deploy. ONNX Runtime has no shipped default.

## Files

- **Inputs.** `-i` selects another NPZ file. The default is `inputs.npz` beside the spec.
- **Recorded states.** `--states` takes an NPZ with `iteration_1` and `iteration_2` for the
  selected state. Each array has examples on axis 0 and no graph batch axis. Include
  `predictions` with shape `(2, N, ...)` to compute output agreement. The toolchain and version
  can be stored as string arrays in the NPZ or in the companion `.jobs.json`.
- **Answers.** For a build run in ONNX Runtime, `--answers` reads an NPZ with a single array
  of correct answers. Negative entries mark positions to skip. Accuracy below 50% of reference
  accuracy fails the check. Accuracy from 50% up to 95% is reported as degraded.
- **Reference.** `--save-reference FILE.npz` saves the reference run. Read it with
  `firstlight.Reference.load(path, spec)`. The graph and limit must match. For a two-iteration
  check saved without answers, pass `dataclasses.replace(spec, limit=2)`.

## GitHub Action

The action runs `firstlight check` on a build under ONNX Runtime and fails the job when the build
fails. Without `threshold`, it uses the thresholds saved in the spec.

```yaml
- uses: actions/setup-python@v5
  with:
    python-version: "3.10"
- uses: stevenkolawole/firstlight@main
  with:
    spec: model/spec.json
    build: model/build.onnx
    inputs: model/inputs.npz
```

## Verdicts

`check` exits with 0 for a pass, 1 for a failed check, or 2 for an error. Its cosine measures
the selected state. For faults in later operations such as the output head, use output
agreement when predictions are available, or measure accuracy with `--answers`.

When a build fails:

1. Read the cosine after iteration 1 and the lowest cosine of one input, both printed by `check`.
   A low cosine after iteration 1 means the build is wrong from its first iteration. A low cosine
   on one input means only some inputs are wrong.
2. Confirm with `--answers` if you have the correct answers.
3. Rebuild with another quantizer or precision and check again, or [repair](repair.md) the run.

Run `firstlight replay` to reproduce the [paper's](https://arxiv.org/abs/2611.39471)
comparison on held-out phones and A100s. [Pricing replay](pricing.md) covers energy and time.
