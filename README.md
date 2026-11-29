# FirstLight

A quantized or compiled build of a model can run without an error and still compute wrong answers. Of 280 builds
of looped models compiled for phones, GPUs and boards, 94 did. FirstLight finds such a build in two iterations,
without labels: it runs the build and the fp32 model on the same inputs, and compares their hidden states after
iteration 2. A build whose hidden state has left the fp32 model's path fails the check.

FirstLight is for looped models: models that apply the same block again and again to a hidden state (TRM, HRM,
DeepThinking, equilibrium models). The check reads the hidden state after the second iteration, where every broken
build in the paper had already left the fp32 model's path.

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
   fail  cosine 0.0558  threshold 0.8557  margin -0.7999  (iteration 2, 10 inputs)
   ```

3. Do the check on the build from ONNX Runtime's own quantizer. Replace `builds/w8a8_sym.onnx` with
   `builds/w8a8_ort.onnx`. This build passes the check (exit code 0, cosine 0.9984).
<!-- ste: end -->

Each check takes about 2 s on a laptop CPU (measured: 1.5 s). The threshold, 0.8557, is the lowest cosine of a
correct build among the paper's L40S TensorRT builds; no threshold has been set for ONNX Runtime builds yet.

## Check your own model

A model is a `spec.json` file next to an ONNX graph of one iteration. The graph takes each tensor of the hidden
state and each task input by name, and gives `<name>_out` for each tensor of the hidden state and `logits`.

| Key | Meaning |
|---|---|
| `graph` | The ONNX graph of one iteration. |
| `states` | The names of the tensors of the hidden state. |
| `inputs` | The names of the task inputs, which stay the same in each iteration. |
| `check_state` | The tensor of the hidden state that the check compares. |
| `start` | The hidden state before iteration 1: an `.npz` file, or an ONNX graph from the task inputs. |
| `halt` | The output that halts an input when it is more than 0, or `null`. |
| `limit` | The maximum number of iterations, at least 2. |

The build is a second ONNX graph with the same tensor names. `inputs.npz` holds one array for each task input, with
the inputs on axis 0.

<!-- ste: descriptive -->
FirstLight gives the inputs to the graph one at a time. Thus each graph input and each tensor of the hidden state has
a batch axis of size 1. In `inputs.npz`, each array holds N arrays of the shape that the graph takes, stacked on
axis 0. A start `.npz` file holds each tensor of the hidden state with its batch axis of 1. In the DeepThinking
example, the graph takes `x` with the shape (1, 3, 72, 72) and `thought` with the shape (1, 128, 72, 72), and
`inputs.npz` holds `x` with the shape (10, 1, 3, 72, 72).

When `halt` is `null`, the run stops at `limit`. The check reads iteration 2 in each case.

For a new model or toolchain, use as the threshold the lowest cosine of the builds that you know are correct from
their accuracy. The Python function `firstlight.calibrate` gives this value.

The folder `examples/tiny_looped/` holds a model of one iteration, h_out = tanh(W h + U x), with a correct build and
a broken build. Its script `make_example.py` writes the files again from PyTorch. Only this script needs torch.
<!-- ste: end -->

## In CI

`action.yml` runs the same check in a GitHub workflow and fails the job when the build fails.

## For developers

- [plan/STATE.md](plan/STATE.md): where the work stands and what waits on a decision.
- [plan/LOOP.md](plan/LOOP.md): the rules every change obeys.
- [plan/targets.yaml](plan/targets.yaml): the measured numbers the tool must reproduce.
- [docs/glossary.md](docs/glossary.md): the one approved term for each thing.
