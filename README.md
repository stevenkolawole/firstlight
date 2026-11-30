# FirstLight

A quantized or compiled build of a model can run without an error and still compute wrong answers. Of 280 builds
of looped models compiled for phones, GPUs and boards, 94 did. FirstLight finds such a build in two iterations,
without answers: it runs the build and the fp32 model on the same inputs, and compares their hidden states after
iteration 2. Answers are needed once, on a few builds, to set the threshold. A build whose hidden state has left the fp32 model's path fails the check.

FirstLight is for looped models: models that apply the same block again and again to a hidden state (TRM, HRM,
DeepThinking, equilibrium models). The check reads the hidden state after the second iteration, where every broken
build among the paper's 280 builds had already left the fp32 model's path.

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

2. Do the check on the broken build:

   ```
   .venv/bin/firstlight check examples/deepthinking_maze/spec.json \
       examples/deepthinking_maze/builds/w8a8_sym.onnx \
       -i examples/deepthinking_maze/inputs.npz -t 0.8557
   ```

   The build fails the check (exit code 1):

   ```
   fail  cosine 0.0558  threshold 0.8557  margin -0.7999  (iteration 2, 10 inputs)  fails on: cosine
   iteration 1 cosine 0.1420  lowest input cosine 0.0529 (iteration 2)
   output agreement 0.1749 (iteration 2, all positions)
   ```

3. Do the check on the build from ONNX Runtime's own quantizer. Replace `builds/w8a8_sym.onnx` with
   `builds/w8a8_ort.onnx`. This build passes the check (exit code 0, cosine 0.9984).
<!-- ste: end -->

A fail means that the build's hidden state is farther from the fp32 model's than that of any build the threshold
was set on. Such a build can be degraded or broken; `--answers` shows which.

`w8a8_sym` fails because of its quantization steps. TensorRT takes only symmetric INT8, so the graph that ONNX
Runtime's quantizer wrote (`w8a8_ort`, unsigned 8-bit activations with a zero point) was rewritten with each
activation on a symmetric signed 8-bit grid that covers the same range. The rewrite never clips, but for a tensor
that is never negative, such as the output of a ReLU, the grid is up to 2 times coarser (from the paper's research
code, which is not public; TensorRT then built this graph). Which tensor of DeepThinking this breaks was not isolated. The model and
its weights are the DeepThinking maze network of Bansal et al., "End-to-end Algorithm Synthesis with Recurrent
Networks: Logical Extrapolation Without Overthinking" (NeurIPS 2022). The weights are the maze checkpoint
`training-rusty-Tayla` from [aks2203/deep-thinking](https://github.com/aks2203/deep-thinking), under its MIT licence
(`examples/deepthinking_maze/LICENSE-deepthinking`).

Each check takes about 2 s on a laptop CPU (measured: 1.5 s on an AMD Ryzen 7 PRO 7840U). The threshold, 0.8557,
is the lowest cosine of a correct build among the paper's L40S TensorRT builds; no threshold has been set for ONNX
Runtime builds yet.

### Why not compare the answers

The obvious check compares the build's answers with the fp32 model's. After two iterations, with its threshold set
the same way, that check misses 5 of the 47 broken held-out phone builds and 8 of the 16 broken builds on the A100
(replayed in `tests/test_check.py`). Simulating the quantized graph on the host does not find them either: of the 46
broken phone builds that the paper simulated, 30 are correct on the host and 5 more fall only a few puzzles short,
because the device's toolchain introduced the error.

The laptop example does not show this gap. Its broken build is far enough off that its answers show the fault too:
after iteration 2, 17.5% of its maze cells agree with the fp32 model's answers, against 99.0% for the ONNX Runtime
quantizer's build; over the scored cells only (the cells that are not walls), 27.3% against 99.3% (measured on the
10 mazes, replayed in `tests/test_cli.py`). The example shows the check working, not the answer comparison missing.

### Limits

The example has 10 inputs, one model and two INT8 builds. The claim covers correct and broken builds; degraded
builds, between 50% and 95% of the fp32 model's accuracy, are outside it. The threshold 0.8557 was set on L40S
TensorRT builds, not on ONNX Runtime builds. `examples/deepthinking_maze/answers.npz` holds the solutions of the 10
mazes.

### What the cosine sees

The cosine sees only a fault that reaches `check_state`. A fault after it, for example in the output head that
turns the hidden state into `logits`, leaves the cosine at 1.0: a first-time user's build with a broken head
passed with cosine 1.0000 and solved 11 of 200 inputs, against 193 for the fp32 model. Two signals cover such a
fault. `check` gives the output agreement after iteration 2 on each run: the share of answer positions where the
build's answer equals the fp32 model's. `--agreement A` fails a build whose output agreement is below A, and
`--answers` fails a build whose accuracy is broken. When the start state is zero, a broken recurrent weight
multiplies zero in iteration 1, so it cannot show before iteration 2; how much it shows then depends on the model.

## Check your own model

A model is a `spec.json` file next to an ONNX graph of one iteration. The graph takes each tensor of the hidden
state and each task input by name, and gives `<name>_out` for each tensor of the hidden state. It gives `logits`
only if you measure the accuracy with `--answers`. The check needs the first five keys; the other keys are optional.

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

The build is a second ONNX graph with the same tensor names. `inputs.npz` holds one array for each task input, with
the inputs on axis 0.

<!-- ste: descriptive -->
FirstLight gives the inputs to the graph one at a time. Thus each graph input and each tensor of the hidden state has
a batch axis of size 1. In `inputs.npz`, each array holds N arrays of the shape that the graph takes, stacked on
axis 0. A start `.npz` file holds each tensor of the hidden state with its batch axis of 1. In the DeepThinking
example, the graph takes `x` with the shape (1, 3, 72, 72) and `thought` with the shape (1, 128, 72, 72), and
`inputs.npz` holds `x` with the shape (10, 1, 3, 72, 72).

<!-- ste: end -->

To export a step of a PyTorch model, export one iteration with the names of the contract:

```python
torch.onnx.export(step, (h, x), "step.onnx", dynamo=False,
                  input_names=["h", "x"], output_names=["h_out", "logits"])
```

Here `h` and `x` have the batch axis of 1. `examples/tiny_looped/make_example.py` is a complete script.

<!-- ste: descriptive -->
When `halt` is `null`, the run stops at `limit`. The check reads iteration 2 in each case.

Without `-t`, `firstlight check` gives the cosine and no verdict (exit code 0).

### The threshold

A correct build is a build with a measured accuracy of 95% or more of the accuracy of the fp32 model. This is the
label rule of the paper. A build that is near to the fp32 model because of how you made it, for example a copy of
the fp32 graph, does not show the range of correct builds.

If you have a varied set of correct builds, set the threshold with `firstlight calibrate`. It gives the cosine of
each build, the lowest and the highest cosine, and the lowest cosine as the threshold:

    firstlight calibrate SPEC -i INPUTS BUILD [BUILD ...] --answers ANSWERS.npz

If you have the correct answers, give `--answers`. This is the recommended procedure. `calibrate` then runs the
reference and each build to `limit` and gives the accuracy and the label of each build. A build is correct when its
accuracy is 95% or more of the accuracy of the reference. `calibrate` sets the threshold from the correct builds
only, and gives the name and the label of each build that it does not use. If no build is correct, it stops with
exit code 2. Without `--answers`, `calibrate` uses each build that you give as a correct build.

`calibrate` gives two values. Give the value on the `threshold` line to `check -t`. Give the value on the
`agreement threshold` line to `check --agreement`. Keep some correct builds out of the calibration, and do the check
on them, to see whether the thresholds hold for builds that did not set them.

A threshold is only as good as the correct builds behind it. One or two builds give a threshold that can be too
high, and a broken build among them gives a threshold that is too low. `calibrate` gives a warning when it has
fewer than 10 builds, when all the cosines are within 0.01 of each other, or when the lowest cosine is below 0.5.
It rounds the threshold down to 4 decimals, so that each of its builds passes. The paper set its thresholds from 65
correct phone builds and 29 correct L40S builds.

If you do not have a varied set of correct builds, you can use the threshold of the paper for the toolchain, but
it is a second choice. The threshold 0.8207 is for QNN through Qualcomm AI Hub with QAIRT 2.45, which AI Hub no
longer offers. The threshold 0.8557 is for TensorRT 10.13.3.9 on the L40S (the version in the
paper's TensorRT result records). In the paper, these thresholds stayed the same for held-out builds of the
paper's models, at new precisions and on new devices, with no missed broken build and no false alarm. Your model
can be different. Thus, use `calibrate` on varied correct builds when you can. There is no threshold for ONNX
Runtime builds yet.

A build fails the check when its hidden state is farther from the fp32 model's than that of each build that the
threshold came from. Such a build can be degraded or broken. `--answers` shows which. In the paper, the cosine did
not separate degraded builds from correct builds, and the claim of no miss is for broken builds.

<!-- ste: end -->

<!-- ste: procedural -->
If a build fails the check, do these steps:

1. Read the cosine after iteration 1 and the lowest cosine of one input. A low cosine after iteration 1 shows that
   the build is wrong from its first iteration. A low cosine for one input shows that some inputs are wrong.
2. Make sure of the result with `--answers`, if you have the correct answers.
3. Make a new build with a different quantizer or a different precision, and do the check again.
<!-- ste: end -->

<!-- ste: descriptive -->

For `check_state`, select the tensor of the hidden state that carries the answer to the subsequent iteration. For
TRM and HRM, this is the high-level state `z_H`.

To check states from a device, give `--states FILE.npz` in place of BUILD. The file holds two arrays,
`iteration_1` and `iteration_2`: the check state after each iteration, with the N inputs on axis 0 and no batch
axis. For the DeepThinking example, each array has the shape (10, 128, 72, 72). With `--states`, FirstLight does
not run the build. `calibrate` also takes `--states` with one file for each build.

With `--answers FILE.npz`, `check` also runs the reference and the build to `limit` and gives the accuracy of each.
The file holds one array: the correct answer of each input, with the inputs on axis 0. For a model that gives one
class for each input, the array has the shape (N,). For DeepThinking, whose `logits` have the shape (1, 2, 72, 72)
with the classes on axis 1, the array has the shape (N, 72, 72). A build whose accuracy is less than 50% of the
accuracy of the reference fails the check (`fails on: accuracy`), whatever its cosine. A build between 50% and 95%
keeps the verdict of the cosine, and its first line says `accuracy: degraded`. The check took 1.3 s and `--answers`
took 73 s on the same build, about 55 times as long (measured on the 10 mazes at a load average of about 10).
A negative answer marks a position that is not scored, for example a wall of a maze. For the broken DeepThinking
build, `--answers examples/deepthinking_maze/answers.npz` adds the line
`accuracy at iteration 300: reference 10 of 10, build 0 of 10`. The run to iteration 300 takes 77 s to 194 s on
the laptop, as the load on the laptop changes (measured: 107 s for the broken build and 77 s for the correct build
at a load average of 12; a reviewer measured 135 s and 194 s).

The folder `examples/tiny_looped/` holds a model of one iteration, h_out = tanh(W h + U x), with a correct build and
a broken build. Its script `make_example.py` writes the files again from PyTorch. Only this script needs torch.
The example has one correct build, so `calibrate` gives its thresholds with two warnings. Do not use a threshold from
one build for real builds.
<!-- ste: end -->

```
firstlight calibrate examples/tiny_looped/spec.json examples/tiny_looped/builds/fp16_weights.onnx \
    -i examples/tiny_looped/inputs.npz
warning: only 1 build (fewer than 10). The threshold is only as wide as these builds: ...
warning: the cosines lie within 0.0000 of each other (less than 0.01). The threshold is only as wide as ...
cosine 1.0000  agreement 1.0000  examples/tiny_looped/builds/fp16_weights.onnx
agreement threshold 1.0000  (builds: 1; lowest 1.000000, highest 1.000000; iteration 2, 10 inputs)
threshold 0.9999  (builds: 1; lowest 1.000000, highest 1.000000; iteration 2, 10 inputs)

firstlight check examples/tiny_looped/spec.json examples/tiny_looped/builds/fp16_weights.onnx \
    -i examples/tiny_looped/inputs.npz -t 0.9999
pass  cosine 1.0000  threshold 0.9999  margin +0.0001  (iteration 2, 10 inputs)
iteration 1 cosine 1.0000  lowest input cosine 1.0000 (iteration 2)
output agreement 1.0000 (iteration 2, all positions)

firstlight check examples/tiny_looped/spec.json examples/tiny_looped/builds/negated_weights.onnx \
    -i examples/tiny_looped/inputs.npz -t 0.9999
fail  cosine -0.2368  threshold 0.9999  margin -1.2367  (iteration 2, 10 inputs)  fails on: cosine
iteration 1 cosine -1.0000  lowest input cosine -0.8393 (iteration 2)
output agreement 0.2000 (iteration 2, all positions)
```

## In CI

`action.yml` runs the same check in a GitHub workflow and fails the job when the build fails.

## Citation

The arXiv link follows.

```bibtex
@misc{kolawole2026intelligence,
  title  = {Intelligence per Iteration: Auditing the Cost of Looped Models on Edge Devices},
  author = {Kolawole, Steven and Jim, Pearse and Busoye, Opegbemi M. and Smith, Virginia},
  year   = {2026}
}
```

FirstLight is released under the Apache License 2.0 ([LICENSE](LICENSE)).

## For developers

- [plan/STATE.md](plan/STATE.md): where the work stands and what waits on a decision.
- [plan/LOOP.md](plan/LOOP.md): the rules every change obeys.
- [plan/targets.yaml](plan/targets.yaml): the measured numbers the tool must reproduce.
- [docs/glossary.md](docs/glossary.md): the one approved term for each thing.
