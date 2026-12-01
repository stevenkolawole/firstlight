# FirstLight

A quantized or compiled build can run without an error and compute wrong answers. Of 280 builds of looped models
(models that apply one block again and again to a hidden state, such as TRM and DeepThinking), 94 did, under every
toolchain checked: QNN, TensorRT and ONNX Runtime. FirstLight finds such a build in two iterations and without
correct answers, from the cosine between its hidden state and the fp32 model's. With one threshold per toolchain,
the check caught all 63 broken held-out builds (47 on phones, 16 on an A100) and flagged none of the 52 correct
ones, on models, precisions and devices the thresholds never saw. Output agreement, with a threshold carried the
same way, missed 13 of the 63, and host simulation of the quantized graph passed 30 of 46 broken phone builds.

| Signal, compared with the fp32 model | Broken phone builds missed, of 47 | Broken A100 builds missed, of 16 |
|---|---|---|
| **Hidden state, iteration 2 (the check)** | **0** | **0** |
| Hidden state, iteration 1 | — | 2 |
| Output agreement, iteration 2 | 5 | 8 |
| Host simulation of the quantized graph | 30 pass, of 46 simulated | — |

— : not measured on that set.

![Cosine of a build's hidden state with the fp32 model's, by iteration](docs/figures/check_trajectory.png)

*After two iterations, every broken build's hidden state is farther from the fp32 model's than any correct build's,
and it does not come back. Bands span all builds, lines are medians, dashed lines are the thresholds (from the
paper).*

`firstlight replay` prints the table above from the paper's records ([how it is replayed](docs/reference.md#replay)).

A looped model runs the same operations at every iteration and passes its hidden state to the next, so a faulty
operation errs at every iteration and each error carries forward. A broken build therefore leaves the fp32 model's
path within two iterations and does not return, while a correct build stays near it: after iteration 2 on the
datacenter GPUs, the median cosine is 0.15 for broken builds against 1.00 for correct ones. The reference must be
the fp32 run, because a host simulation of the quantized graph shares the graph's faults and misses the device's.
One iteration is too early, because the hidden state after iteration 1 separates most broken builds from correct
ones but misses 2 of the 16 on the A100.

## Quickstart (on a laptop, no device needed)

The example is a DeepThinking maze solver with two INT8 builds made by different quantizers. One of the two builds
is broken: it solves no mazes, and ONNX Runtime runs it without an error.

<!-- ste: procedural -->
1. Clone the repository and install the package:

   ```
   git clone https://github.com/stevenkolawole/firstlight && cd firstlight
   python -m venv .venv && .venv/bin/pip install -e .
   ```

   The quickstart does not need torch.

2. Copy the example folder to a working folder. `calibrate` writes into the spec file, and the copy keeps the
   example in the repository unchanged:

   ```
   cp -r examples/deepthinking_maze maze
   ```

3. Do the check on the broken build:

   ```
   .venv/bin/firstlight check maze/spec.json maze/builds/w8a8_sym.onnx -t 0.8557
   ```

   The build fails the check (exit code 1):

   ```
   fail  cosine 0.0558  threshold 0.8557  margin -0.7999  (iteration 2, 10 inputs)  fails on: cosine
   iteration 1 cosine 0.1420  lowest input cosine 0.0529 (iteration 2)
   output agreement 0.1749 (iteration 2, all positions)
   ```

4. Do the check on the build from ONNX Runtime's own quantizer. Replace `builds/w8a8_sym.onnx` with
   `builds/w8a8_ort.onnx`. This build passes the check (exit code 0):

   ```
   pass  cosine 0.9984  threshold 0.8557  margin +0.1427  (iteration 2, 10 inputs)
   iteration 1 cosine 0.9999  lowest input cosine 0.9984 (iteration 2)
   output agreement 0.9897 (iteration 2, all positions)
   ```
<!-- ste: end -->

Each check takes ~2 s on a laptop CPU. A run to the iteration limit, scored against correct answers, takes 24× the
iterations for 48-iteration Sudoku models and 150× for DeepThinking's 300. The threshold 0.8557 is the one the paper set on its TensorRT builds on an
L40S (0.856 in the paper). `w8a8_sym` is an explicit INT8 graph of the kind TensorRT takes: the graph from ONNX
Runtime's quantizer (`w8a8_ort`), rewritten so that each activation sits on a symmetric signed 8-bit grid over the
same range. In the paper, every explicit INT8 build on the datacenter GPUs is broken (24 of 24), and ONNX Runtime
fails on the same DeepThinking graph, so the fault lies in the graph's quantization steps.

## Check your own model

A model is a `spec.json` file next to an ONNX graph of one iteration. The graph takes each tensor of the hidden
state and each task input by name, and gives `<name>_out` for each tensor of the hidden state. It gives `logits`
only if you measure the accuracy with `--answers`. The check needs the first five keys.

| Key | Meaning |
|---|---|
| `graph` | The ONNX graph of one iteration. |
| `states` | The names of the tensors of the hidden state. |
| `inputs` | The names of the task inputs, which stay the same in each iteration. |
| `check_state` | The tensor of the hidden state that the check compares. |
| `start` | The hidden state before iteration 1: an `.npz` file, or an ONNX graph from the task inputs. |
| `halt` | Optional. The output that halts an input when it is more than 0, or `null`. |
| `limit` | Optional. The maximum number of iterations, at least 2. `--answers` needs it. |
| `classes_axis` | Optional. The axis of `logits` that holds the classes (default -1; 1 for DeepThinking). |
| `thresholds` | Written by `calibrate`: `cosine`, `agreement` when the graph gives `logits`, and `set_on`, the builds that set them. |

<!-- ste: descriptive -->
The build is a second ONNX graph with the same tensor names. FirstLight gives the inputs to each graph one at a
time. Thus each graph input and each tensor of the hidden state has a batch axis of size 1. In `inputs.npz`, each
array holds N arrays of the shape that the graph takes, stacked on axis 0. A start `.npz` file holds each tensor of
the hidden state with its batch axis of 1.

In the DeepThinking example, the graph takes `x` with the shape (1, 3, 72, 72) and `thought` with the shape
(1, 128, 72, 72). The file `inputs.npz` holds `x` with the shape (10, 1, 3, 72, 72).

For `check_state`, select the tensor of the hidden state that carries the answer to the subsequent iteration. For
TRM and HRM, this is the high-level state `z_H`. When `halt` is `null`, the run stops at `limit`. The check reads
iteration 2 in each case.
<!-- ste: end -->

To get the graph from a PyTorch model, export one iteration with the names of the contract:

```python
torch.onnx.export(step, (h, x), "step.onnx", dynamo=False,
                  input_names=["h", "x"], output_names=["h_out", "logits"])
```

Here `h` and `x` have the batch axis of 1. `examples/tiny_looped/` holds the smallest complete model,
h_out = tanh(W h + U x): `spec.json`, `step.onnx`, `start.npz`, `inputs.npz`, and two builds made by
`make_example.py` from PyTorch. `builds/fp16_weights.onnx` is correct and passes the check;
`builds/negated_weights.onnx` is broken and fails it.

<!-- ste: descriptive -->
A correct build is a real build of your model that your toolchain compiled and that gives correct answers. The
unmodified fp32 graph is not a build: its cosine is 1 by definition, so it sets no threshold. With `--answers`,
`calibrate` runs each build to `limit` and labels it by its accuracy, so a broken build that you give by mistake
does not set the threshold.
<!-- ste: end -->

### The thresholds

<!-- ste: procedural -->
1. Make 10 or more builds of your model with your toolchain, at different precisions and with different
   quantizers.
2. Give the builds and the correct answers of the inputs to `firstlight calibrate`:

   ```
   firstlight calibrate SPEC -i INPUTS BUILD [BUILD ...] --answers ANSWERS.npz
   ```

3. Do the check on a build:

   ```
   firstlight check SPEC BUILD
   ```

   `calibrate` writes the thresholds into the spec file, and `check` reads them from it. The `check with:` line
   of `calibrate` gives the same check with the thresholds as flags. Each `calibrate` replaces the thresholds
   that the spec holds, so the spec holds the thresholds of the last calibration only.
4. Do the check on correct builds that you kept out of the calibration. Make sure that each of them passes.
<!-- ste: end -->

`calibrate`'s labels, its warnings, an example run and the paper's thresholds are in
[docs/reference.md](docs/reference.md#calibrate).

### The check

<!-- ste: descriptive -->
`firstlight check` needs a threshold. It uses `-t` if you give it, and the `thresholds` of the spec if not. With
`-t`, it uses no threshold of the spec: the agreement threshold then comes only from `--agreement`. With the
thresholds of the spec, the last line of `check` gives the builds that set them.
Without both, it stops with exit code 2 and gives the `calibrate` command that sets the threshold. FirstLight has
no default threshold for your model. A build fails the check when its cosine is below the threshold. It also
fails when its output agreement is below the agreement threshold: `--agreement A`, or the one in the spec when
both runs give answers. Without `-i`, `check`, `calibrate` and `device` read `inputs.npz` next to the spec.

The formats of the `--states` and `--answers` files are in [docs/reference.md](docs/reference.md#files).

<!-- ste: procedural -->
If a build fails the check, do these steps:

1. Read the cosine after iteration 1 and the lowest cosine of one input. A low cosine after iteration 1 shows that
   the build is wrong from its first iteration. A low cosine for one input shows that some inputs are wrong.
2. Make sure of the result with `--answers`, if you have the correct answers.
3. Make a new build with a different quantizer or a different precision, and do the check again.
<!-- ste: end -->

## Check on a device

`firstlight device` runs a build on a phone through Qualcomm AI Hub for 2 iterations and writes the file that
`check --states` reads. The steps, the options and a broken Galaxy S25 build to check
(`examples/hrm_maze_s25/`) are in [docs/device.md](docs/device.md).

## In CI

`action.yml` runs the same check in a GitHub workflow and fails the job when the build fails.

## Limits

- The cosine sees only a fault that reaches `check_state`. A fault after it, for example in the output head that
  turns the hidden state into `logits`, leaves the cosine at 1.0: one such build passed with cosine 1.0000 and
  solved 11 of 200 inputs, against 193 for the fp32 model. The output agreement that `check` prints on each run
  shows such a fault, `--agreement` fails the build on it, and `--answers` fails a build whose accuracy is broken.
- Degraded builds, between 50% and 95% of the fp32 model's accuracy, pass the check. In the paper, the hidden
  state of a degraded build matches that of a correct build of the same graph to the third decimal, and the result
  of no miss covers broken builds. `--answers` names a degraded build.
- The paper set thresholds for QNN and TensorRT, and none for ONNX Runtime. The quickstart applies the TensorRT
  threshold to two ONNX Runtime builds, whose cosines (0.0558 and 0.9984) lie far on either side of it.
- The quickstart example's broken build is far enough from the fp32 model that its output agreement shows the
  fault too (0.1749 against 0.9897). For a miss of output agreement, see the Galaxy S25 Maze build `w8a8_t` in
  [docs/device.md](docs/device.md), one of the 5 broken held-out phone builds that output agreement misses.
- When the start state is zero, a broken recurrent weight multiplies zero in iteration 1 and cannot show before
  iteration 2. How much it shows then depends on the model.

## Citation, credit and licence

The arXiv link follows.

```bibtex
@misc{kolawole2026intelligence,
  title  = {Intelligence per Iteration: Auditing the Cost of Looped Models on Edge Devices},
  author = {Kolawole, Steven and Jim, Pearse and Busoye, Opegbemi M. and Smith, Virginia},
  year   = {2026}
}
```

The example model and its weights are the DeepThinking maze network of Bansal et al., "End-to-end Algorithm
Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking" (NeurIPS 2022): the maze checkpoint
`training-rusty-Tayla` from [aks2203/deep-thinking](https://github.com/aks2203/deep-thinking), under its MIT licence
(`examples/deepthinking_maze/LICENSE-deepthinking`). FirstLight is released under the Apache License 2.0
([LICENSE](LICENSE)).

For developers: [plan/STATE.md](plan/STATE.md) (where the work stands), [plan/LOOP.md](plan/LOOP.md) (the rules
each change obeys), [plan/targets.yaml](plan/targets.yaml) (the measured numbers the tool reproduces) and
[docs/glossary.md](docs/glossary.md) (the approved terms).
