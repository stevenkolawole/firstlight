# Reference

Details of the commands that the [README](../README.md) leaves out.

## Replay

Each threshold was set on other builds: the phone threshold on a first set of phone builds, the A100's on the
builds of an L40S. The numbers are those of the paper (its check table and its section on silent faults).
`firstlight replay` prints the check table of the README from the paper's records, which ship with the
package, and `tests/test_check.py` and `tests/test_replay.py` replay the thresholds and the misses.

`firstlight replay pricing` reads `firstlight/data/pricing.json`. It predicts the energy per correct answer of
211 recorded runs from the energy of one iteration, as n e / acc(n), and gives the median error on each device.
It also gives the range of measured energy divided by the FLOP estimate, and the Sudoku-MLP accuracy within
100 ms and 1 s on 36 devices. `tests/test_price.py` compares these numbers with the paper.

To read the accuracy within a budget for your model, give the host accuracy after each iteration (the
`accuracy` of `host_run`) and the measured time of one iteration:

```python
from firstlight.price import within_budget

iterations, accuracy = within_budget(curve, ms_per_iteration=26.0, budget_ms=1000.0)
```

The device runs as many iterations as fit in the budget, at most the last iteration of the curve. A correct
build then has the host's accuracy after that many iterations.

## Calibrate

<!-- ste: descriptive -->
With `--answers`, `calibrate` runs the reference and each build to `limit` and gives the accuracy and the label of
each build. A build is correct when its accuracy is 95% or more of the accuracy of the reference (the label rule
of the paper). The threshold is the lowest cosine of the correct builds, rounded down to 4 decimals.
`calibrate` gives the name and the label of each build that it does not use. If no build is correct, it stops with
exit code 2. Without `--answers`, `calibrate` uses each build that you give as a correct build.

`calibrate` gives a warning in each of these conditions:

- It has fewer than 10 correct builds.
- All the cosines are within 0.01 of each other.
- The lowest cosine is below 0.5.
<!-- ste: end -->

On the two builds of the DeepThinking example below, run from its working folder `maze/`,
`calibrate --answers` leaves the broken build out, and warns that one correct build is too few. It runs both
builds to iteration 300, which takes 2 to 3 minutes on a laptop CPU:

```
../.venv/bin/firstlight calibrate spec.json builds/w8a8_ort.onnx builds/w8a8_sym.onnx \
    -i inputs.npz --answers answers.npz
cosine 0.9984  agreement 0.9897  accuracy 10 of 10  correct  builds/w8a8_ort.onnx
cosine 0.0558  agreement 0.1749  accuracy 0 of 10  broken  builds/w8a8_sym.onnx
left out  builds/w8a8_sym.onnx  (broken: accuracy 0 of 10, below 95% of the reference's 10 of 10)
agreement threshold 0.9897  (builds: 1; lowest 0.989738, highest 0.989738; iteration 2, 10 inputs)
threshold 0.9984  (builds: 1; lowest 0.998436, highest 0.998436; iteration 2, 10 inputs)  written to spec.json
check with: firstlight check spec.json BUILD -i inputs.npz --agreement 0.9897 -t 0.9984
warning: only 1 build (fewer than 10). The threshold is only as wide as these builds: ...
warning: the cosines lie within 0.0000 of each other (less than 0.01). The threshold is only as wide as ...
```

The paper's thresholds are 0.8207 for QNN through Qualcomm AI Hub with QAIRT 2.45, set on 65 correct phone builds,
and 0.8557 for TensorRT 10.13.3.9, set on 29 correct L40S builds. They are FirstLight's defaults for these two toolchain
versions (`firstlight.DEFAULTS`), with the output agreement thresholds 0.7998 for QNN and 0.3850 for TensorRT: the
lowest output agreement of the same correct builds.

## Files

<!-- ste: descriptive -->
To check states from a device, give `--states FILE.npz` in place of BUILD. The file holds two arrays,
`iteration_1` and `iteration_2`: the check state after each iteration, with the N inputs on axis 0 and no batch
axis. For the DeepThinking example, each array has the shape (10, 128, 72, 72). With `--states`, FirstLight does
not run the build. `calibrate` also takes `--states` with one file for each build. To get the output agreement
of states from a device, also put the array `predictions` in the file: the answers of the build after iterations
1 and 2, with the shape (2, N, ...) of the answers of the reference. For a default threshold, also put the
string arrays `toolchain` (`qnn` or `tensorrt`) and `toolchain_version` in the file. `firstlight device` writes
them, and `check` also reads them from the file `<name>.jobs.json` beside the states.

With `--answers FILE.npz`, `check` also runs the reference and the build to `limit` and gives the accuracy of each.
The file holds one array: the correct answer of each input, with the inputs on axis 0. For a model that gives one
class for each input, the array has the shape (N,). For DeepThinking, whose `logits` have the shape (1, 2, 72, 72)
with the classes on axis 1, the array has the shape (N, 72, 72). A negative answer marks a position that is not
scored, for example a wall of a maze.

A build whose accuracy is less than 50% of the accuracy of the reference fails the check (`fails on: accuracy`),
whatever its cosine. A build between 50% and 95% keeps the verdict of the cosine, and its first line says
`accuracy: degraded`. For the broken DeepThinking build, `--answers examples/deepthinking_maze/answers.npz` adds
the line `accuracy at iteration 300: reference 10 of 10, build 0 of 10`.
<!-- ste: end -->

## Save the reference

`firstlight check --save-reference FILE.npz` writes the reference of the host run to a file:
the check state after iterations 1 and 2, and the answers, the accuracy and the halting output
after each iteration when the run gives them. The file also holds `record`, one line of JSON
with the schema version, the versions of FirstLight and ONNX Runtime, the sha256 of the graph,
the limit and the number of inputs. Without `--answers`, `check` runs 2 iterations, so the limit
in the record is 2. `firstlight.Reference.load(FILE, spec)` reads the file back. It stops with an
error when the schema version is not the current one, or when the graph or the limit of the spec
differ from those in the record. For a file from `check` without `--answers`, give the spec with
the limit 2: `Reference.load(FILE, dataclasses.replace(spec, limit=2))`.

## The DeepThinking example

The example is a DeepThinking maze solver with two INT8 builds made by different quantizers. One of the two builds
is broken: it solves no mazes, and ONNX Runtime runs it without an error. The example also shows `calibrate`.

<!-- ste: procedural -->
1. Install the package as in the first run of the [README](../README.md). Copy the example folder to a working
   folder. `calibrate` writes into the spec file, and the copy keeps the example in the repository unchanged:

   ```
   cp -r examples/deepthinking_maze maze
   ```

2. Do the check on the broken build:

   ```
   .venv/bin/firstlight check maze/spec.json maze/builds/w8a8_sym.onnx -t 0.8557
   ```

   The build fails the check (exit code 1):

   ```
   fail  cosine 0.0558  threshold 0.8557  margin -0.7999  (iteration 2, 10 inputs)  fails on: cosine
   iteration 1 cosine 0.1420  lowest input cosine 0.0529 (iteration 2)
   output agreement 0.1749 (iteration 2, all positions)
   ```

3. Do the check on the build from ONNX Runtime's own quantizer. Replace `builds/w8a8_sym.onnx` with
   `builds/w8a8_ort.onnx`. This build passes the check (exit code 0):

   ```
   pass  cosine 0.9984  threshold 0.8557  margin +0.1427  (iteration 2, 10 inputs)
   iteration 1 cosine 0.9999  lowest input cosine 0.9984 (iteration 2)
   output agreement 0.9897 (iteration 2, all positions)
   ```
<!-- ste: end -->

The threshold 0.8557 is the one the paper set on its TensorRT builds on an L40S (0.856 in the paper).

## The DeepThinking builds

`w8a8_sym` is an explicit INT8 graph of the kind TensorRT takes: the graph from ONNX Runtime's quantizer
(`w8a8_ort`), rewritten so that each activation sits on a symmetric signed 8-bit grid over the same range. In the
paper, every explicit INT8 build on the datacenter GPUs is broken (24 of 24), and ONNX Runtime fails on the same
DeepThinking graph, so the fault lies in the graph's quantization steps.

## Export from PyTorch

`firstlight.export` writes the graph, the start and the spec from a PyTorch function of one
iteration. It needs torch: `pip install -e .[export]`. The function takes two dicts of tensors,
the hidden state and the task inputs, and returns a dict with each tensor of the hidden state by
its name, and optionally `logits` and the halting output:

```python
import torch
import firstlight

W, U = torch.randn(16, 16) * 0.4, torch.randn(16, 8) * 0.4

def iteration(state, inputs):
    h = torch.tanh(state["h"] @ W.T + inputs["x"] @ U.T)
    return {"h": h, "logits": h[:, :4]}

spec = firstlight.export(iteration, {"h": torch.zeros(1, 16)}, {"x": torch.randn(1, 8)},
                         "my_model", limit=10)
```

Each example tensor has the batch axis of 1. Give the task inputs real values, not zeros, so that
the comparison below sees the computation. The example hidden state is the hidden state
before iteration 1 and goes to `start.npz`. `export` writes `step.onnx`, `start.npz` and
`spec.json` into the folder (the fourth argument, created if missing), validates them, and runs 2 iterations in PyTorch and in ONNX
Runtime. It stops with an error that gives the largest difference when the two runs differ. A
Python `if` on a tensor value or a random number in the iteration causes such a difference,
because the graph keeps the value of the export.

The keyword arguments:

| Argument | Meaning |
|---|---|
| `check_state` | The tensor of the hidden state that the check compares. Needed when the hidden state has more than one tensor. |
| `start` | A function from the task inputs to the hidden state before iteration 1, for a model whose start depends on its inputs (for example an embedding). `export` writes it to `start.onnx`. |
| `halt` | The name of the halting output in the returned dict. |
| `limit`, `classes_axis` | Written to the spec as they are. |

A method of a `torch.nn.Module` is also an iteration, for example `model.iteration`; its weights
go into the graph. A count of iterations that the model reads, such as the time step of a
Universal Transformer, is a tensor of the hidden state that each iteration adds 1 to. A task
input that only the start uses stays an input of `step.onnx`, because the contract needs it.

`torch.onnx.export` also gives the graph without the helper. Give it the names of the contract:

```python
torch.onnx.export(step, (h, x), "step.onnx", dynamo=False,
                  input_names=["h", "x"], output_names=["h_out", "logits"])
```

Here `h` and `x` have the batch axis of 1.

<!-- ste: descriptive -->
In the DeepThinking example, the graph takes `x` with the shape (1, 3, 72, 72) and `thought` with the shape
(1, 128, 72, 72). The file `inputs.npz` holds `x` with the shape (10, 1, 3, 72, 72).
<!-- ste: end -->

## Benchmark

The script scores output agreement after iteration 2 on the held-out phones, with its threshold from the first
phone set. Replace the two scores with the scores of your detector.

```python
import json
from importlib.resources import files

from firstlight import calibrate

data = files("firstlight") / "data"
first = json.loads((data / "phone_first_set.json").read_text())["builds"]
held = json.loads((data / "phone_held_out.json").read_text())["rows"]
label = {"PASS": "correct", "WARN": "degraded", "FAIL": "broken"}
# The detector: output agreement after iteration 2 (the first set stores 1 - agreement).
threshold = calibrate((1 - b["scores"]["pred_agree_s2"], label[b["label"]]) for b in first)
missed = sum(r["pred_agree_s2"] >= threshold for r in held if r["label"] == "FAIL")
flagged = sum(r["pred_agree_s2"] < threshold for r in held if r["label"] == "PASS")
print(f"threshold {threshold:.4f}  broken missed {missed} of 47  correct flagged {flagged} of 24")
```

## Zero start state

When the start state is zero, a broken recurrent weight multiplies zero in iteration 1 and cannot show before
iteration 2. How much it shows then depends on the model.

## Degraded builds

A degraded build reaches 50% to 95% of the fp32 model's accuracy. In the paper, the hidden state of a degraded
build matches that of a correct build of the same graph to the third decimal, so the check passes it; the result
of no miss covers broken builds.

