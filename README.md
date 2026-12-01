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

Each threshold was set on other builds: the phone threshold on a first set of phone builds, the A100's on the
builds of an L40S. The numbers are those of the paper (its check table and its section on silent faults).
`firstlight replay` prints the table above from the paper's records, which ship with the package, and
`tests/test_check.py` and `tests/test_replay.py` replay the thresholds and the misses.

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
h_out = tanh(W h + U x), with a correct build, a broken build and the script that writes them from PyTorch
(`make_example.py`).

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

On the two builds of the quickstart, run from the working folder `maze/`, `calibrate --answers` leaves the
broken build out, and warns that one correct build is too few. It runs both builds to iteration 300, which
takes 2 to 3 minutes on a laptop CPU:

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
and 0.8557 for TensorRT 10.13.3.9, set on 29 correct L40S builds. They were set on the paper's builds and toolchain
versions, and they are not thresholds for another model.

### The check

<!-- ste: descriptive -->
`firstlight check` needs a threshold. It uses `-t` if you give it, and the `thresholds` of the spec if not. With
`-t`, it uses no threshold of the spec: the agreement threshold then comes only from `--agreement`. With the
thresholds of the spec, the last line of `check` gives the builds that set them.
Without both, it stops with exit code 2 and gives the `calibrate` command that sets the threshold. FirstLight has
no default threshold for your model. A build fails the check when its cosine is below the threshold. It also
fails when its output agreement is below the agreement threshold: `--agreement A`, or the one in the spec when
both runs give answers. Without `-i`, `check`, `calibrate` and `device` read `inputs.npz` next to the spec.

To check states from a device, give `--states FILE.npz` in place of BUILD. The file holds two arrays,
`iteration_1` and `iteration_2`: the check state after each iteration, with the N inputs on axis 0 and no batch
axis. For the DeepThinking example, each array has the shape (10, 128, 72, 72). With `--states`, FirstLight does
not run the build. `calibrate` also takes `--states` with one file for each build. To get the output agreement
of states from a device, also put the array `predictions` in the file: the answers of the build after iterations
1 and 2, with the shape (2, N, ...) of the answers of the reference.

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

<!-- ste: procedural -->
If a build fails the check, do these steps:

1. Read the cosine after iteration 1 and the lowest cosine of one input. A low cosine after iteration 1 shows that
   the build is wrong from its first iteration. A low cosine for one input shows that some inputs are wrong.
2. Make sure of the result with `--answers`, if you have the correct answers.
3. Make a new build with a different quantizer or a different precision, and do the check again.
<!-- ste: end -->

## Check on a device

`firstlight device` runs a build on a phone through Qualcomm AI Hub and writes the file that `check --states`
reads. The toolchain is QNN (`--toolchain qnn`, the default) or TFLite (`--toolchain tflite`).

<!-- ste: procedural -->
1. Install the AI Hub client and write your AI Hub account file. Get the API token from the settings page of AI
   Hub:

   ```
   .venv/bin/pip install -e '.[aihub]'
   .venv/bin/qai-hub configure --api_token API_TOKEN
   ```

   To use a different account file, set `QAIHUB_CLIENT_INI` to its path.

2. Run 2 iterations of the build on the device:

   ```
   .venv/bin/firstlight device examples/tiny_looped/spec.json examples/tiny_looped/step.onnx \
       -i examples/tiny_looped/inputs.npz -o s25_qnn.npz --device "Samsung Galaxy S25"
   ```

   The command compiles the build in one AI Hub job. Then it runs one inference job for each iteration. It gives
   the time of each iteration on the device:

   ```
   compile job jgl9qn8eg  qnn 2.51.0.260929181845 for Samsung Galaxy S25
   iteration 1: 0.040 ms on the device, qnn 2.51.0.260929181845  (inference job jpvyn3m7p)
   iteration 2: 0.043 ms on the device, qnn 2.51.0.260929181845  (inference job jp8dkokz5)
   ```

3. Do the check on the states of the device:

   ```
   .venv/bin/firstlight check examples/tiny_looped/spec.json -i examples/tiny_looped/inputs.npz \
       --states s25_qnn.npz -t 0.8207
   ```

   The build passes the check (exit code 0):

   ```
   pass  cosine 1.0000  threshold 0.8207  margin +0.1793  (iteration 2, 10 inputs)
   iteration 1 cosine 1.0000  lowest input cosine 0.9999 (iteration 2)
   output agreement 1.0000 (iteration 2, all positions)
   ```

4. If the command stops before the end, run the same command again. The file `s25_qnn.jobs.json` keeps the
   id of each AI Hub job. The second run uses the jobs that finished. It starts a job again only if the job failed.
<!-- ste: end -->

<!-- ste: descriptive -->
The host gives the hidden state that the device returned after iteration 1 to the job of iteration 2. The time of
an iteration is the `estimated_inference_time` of the profile of its inference job. The threshold 0.8207 is the
QNN threshold of the paper, set with QAIRT 2.45. The files of the run above are in
`examples/tiny_looped/device/`.
That folder also holds a TFLite run on the same device, at 0.044 ms and 0.046 ms for each iteration. Its states
are the same as the states of QNN, because both toolchains ran each operation on the NPU. TFLite has no
threshold yet. AI Hub gives the QAIRT version of a QNN compile job, but no version for a TFLite compile job.
<!-- ste: end -->

### A broken build on a phone

`examples/hrm_maze_s25/` holds the hidden states and the answers of a broken build that a Galaxy S25 returned
after iterations 1 and 2: the w8a8 Maze HRM build under QNN, on 5 mazes. The fp32 graph (37 MB) is not in git.
On all 50 mazes the build solves none.

<!-- ste: procedural -->
1. Download the fp32 graph from Hugging Face into the example folder:

   ```
   .venv/bin/pip install huggingface_hub
   .venv/bin/python examples/hrm_maze_s25/fetch_graph.py
   ```

2. Do the check on the states of the phone at the QNN threshold:

   ```
   .venv/bin/firstlight check examples/hrm_maze_s25/spec.json \
       --states examples/hrm_maze_s25/s25_states.npz -t 0.8207
   ```

   The build fails the check (exit code 1):

   ```
   fail  cosine 0.7753  threshold 0.8207  margin -0.0454  (iteration 2, 5 inputs)  fails on: cosine
   iteration 1 cosine 0.8128  lowest input cosine 0.7420 (iteration 2)
   output agreement 0.8998 (iteration 2, all positions)
   ```
<!-- ste: end -->

On all 50 mazes the cosine is 0.7677 and the output agreement 0.8865. The graph's Hugging Face repository is
private, because the HRM checkpoint states no licence.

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
- The example has 10 mazes, one model and two INT8 builds. Its broken build is far enough from the fp32 model that
  its output agreement shows the fault too (0.1749 against 0.9897), so the example does not reproduce the 13
  misses of output agreement in the table above.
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
