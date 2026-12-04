# FirstLight

A compiled looped model can run without an error and answer nothing correctly: 94 of the paper's 280 builds did,
under QNN, TensorRT and ONNX Runtime. A loop repeats one block, so a faulty operation errs again at every
iteration, and the hidden state leaves the fp32 model's path within two iterations. FirstLight runs 2 iterations of
a build on the device and compares its hidden state with the fp32 model's by cosine, with no labels and 24 to 150
times fewer iterations than scoring answers (48 for the Sudoku models, 300 for DeepThinking). On held-out builds it
caught 63 of 63 broken builds and flagged 0 of 52 correct ones, where output agreement missed 13. Each toolchain
version needs one threshold: three ship, for QNN at QAIRT 2.45 and 2.51 and for TensorRT 10.13.3.9, and
`firstlight calibrate` sets one for any other version.

QAIRT 2.51 broke Sudoku-MLP w8a8: correct under QAIRT 2.45, it solves 0 puzzles under 2.51, and the check caught it
at iteration 2 (cosine 0.26; [record](plan/experiments/qairt_251_threshold.md)). Run the check again on each
compiler upgrade.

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

After iteration 2 on the datacenter GPUs, the median cosine is 0.15 for broken builds against 1.00 for correct ones,
and a broken build does not come back. The reference must be the fp32 run, because a host simulation of the
quantized graph shares the graph's faults and misses the device's. One iteration is too early, because the hidden
state after iteration 1 separates most broken builds from correct ones but misses 2 of the 16 on the A100.

## First run: a broken phone build that output agreement passes

`examples/hrm_maze_s25/` holds the hidden states and the answers that a Galaxy S25 returned after iterations 1 and 2
for `w8a8_t`, a w8a8 build of the Maze HRM model under QNN (8-bit weights per tensor), on 5 of the 50 mazes. On all
50 mazes the build solves none. The check of the recorded states needs no device and no AI Hub account, and the
first run downloads the 37 MB fp32 Maze graph.

<!-- ste: procedural -->
1. Clone the repository and install the package. The quickstart does not need torch:

   ```
   git clone https://github.com/stevenkolawole/firstlight && cd firstlight
   python -m venv .venv && .venv/bin/pip install -e '.[examples]'
   ```

2. Download the fp32 graph (37 MB) from Hugging Face into the example folder:

   ```
   .venv/bin/python examples/hrm_maze_s25/fetch_graph.py
   ```

3. Do the check on the recorded states, at the default thresholds of QNN at QAIRT 2.45:

   ```
   .venv/bin/firstlight check examples/hrm_maze_s25/spec.json \
       --states examples/hrm_maze_s25/s25_states.npz
   ```

   The build fails the check (exit code 1):

   ```
   fail  cosine 0.7753  threshold 0.8207  margin -0.0453  (iteration 2, 5 inputs)  fails on: cosine
   iteration 1 cosine 0.8128  lowest input cosine 0.7420 (iteration 2)
   output agreement 0.8998 (iteration 2, all positions)  threshold 0.7998  margin +0.1000
   threshold 0.8207, agreement threshold 0.7998: default for qnn 2.45.0 (set on 65 correct phone builds of the paper (phone_first_set.json))
   ```
<!-- ste: end -->

A states file records its toolchain and version (here QNN, QAIRT 2.45.0), so `check` applies the shipped default
without `-t`.

On these 5 mazes the cosine, 0.7753, is below the QNN threshold 0.8207, so the build fails. Its output agreement,
0.8998, is above 0.7998, the lowest output agreement of the 65 correct phone builds that set the thresholds, so
output agreement alone passes it. On all 50 mazes the cosine is 0.7677 and the output agreement 0.8865
(`firstlight/data/phone_held_out.json`): the build is one of the 5 broken held-out phone builds that output
agreement misses.

## Check your own model

Run the build on the device with the shipping toolchain, then check the states that it returns:

```
firstlight device SPEC BUILD -o STATES.npz --device "Samsung Galaxy S25"
firstlight check SPEC --states STATES.npz
```

`firstlight device` compiles the build through Qualcomm AI Hub (QNN by default), runs 2 iterations on the phone, and
writes the states with the toolchain version, so `check` applies the shipped threshold of that version when there is
one. For another version, set the threshold with `calibrate` (below).
With `--toolchain tensorrt` it builds the graph with TensorRT on the local NVIDIA GPU instead (it ran live on an L40S:
[plan/experiments/l40s_int8_check.md](plan/experiments/l40s_int8_check.md)). The steps, the options and the run of a broken Galaxy S25 build are in [docs/device.md](docs/device.md).

`firstlight check SPEC BUILD` without `--states` runs the build on the host under ONNX Runtime. It tests the graph,
not the device: a host simulation of the quantized graph passed 30 of the 46 broken phone builds that it simulated
(the table above).

### The model files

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
| `thresholds` | Written by `calibrate`: `cosine`, `agreement` when the graph gives `logits`, `toolchain` and `version` of the states that set them, and `set_on`, the builds that set them. |

<!-- ste: descriptive -->
The build is a second ONNX graph with the same tensor names. FirstLight gives the inputs to each graph one at a
time. Thus each graph input and each tensor of the hidden state has a batch axis of size 1. In `inputs.npz`, each
array holds N arrays of the shape that the graph takes, stacked on axis 0. A start `.npz` file holds each tensor of
the hidden state with its batch axis of 1.

For `check_state`, select the tensor of the hidden state that carries the answer to the subsequent iteration. For
TRM and HRM, this is the high-level state `z_H`. When `halt` is `null`, the run stops at `limit`. The check reads
iteration 2 in each case.
<!-- ste: end -->

`firstlight.export` writes the graph, the start and the spec from a PyTorch function of one iteration
([docs/reference.md](docs/reference.md#export-from-pytorch)).
`examples/tiny_looped/` holds the smallest complete model, h_out = tanh(W h + U x): `spec.json`, `step.onnx`,
`start.npz`, `inputs.npz`, and two builds made by `make_example.py` from PyTorch. `builds/fp16_weights.onnx` is
correct and `builds/negated_weights.onnx` is broken. ONNX Runtime has no shipped threshold, so the example sets one
with `calibrate` from the fp16 build before the check.

<!-- ste: procedural -->
1. Copy the example folder to a working folder. `calibrate` writes into the spec file, and the copy keeps the
   example in the repository unchanged:

   ```
   cp -r examples/tiny_looped looped
   ```

2. Set the thresholds from the fp16 build:

   ```
   .venv/bin/firstlight calibrate looped/spec.json looped/builds/fp16_weights.onnx
   ```

   With one build, `calibrate` gives two warnings and the threshold 0.9999:

   ```
   cosine 1.0000  agreement 1.0000  looped/builds/fp16_weights.onnx
   agreement threshold 1.0000  (builds: 1; lowest 1.000000, highest 1.000000; iteration 2, 10 inputs)
   threshold 0.9999  (builds: 1; lowest 1.000000, highest 1.000000; iteration 2, 10 inputs)  written to looped/spec.json
   ```

3. Do the check on the broken build:

   ```
   .venv/bin/firstlight check looped/spec.json looped/builds/negated_weights.onnx
   ```

   The build fails the check (exit code 1):

   ```
   fail  cosine -0.2368  threshold 0.9999  margin -1.2367  (iteration 2, 10 inputs)  fails on: cosine, output agreement
   iteration 1 cosine -1.0000  lowest input cosine -0.8393 (iteration 2)
   output agreement 0.2000 (iteration 2, all positions)  threshold 1.0000  margin -0.8000
   thresholds from looped/spec.json, set on: looped/builds/fp16_weights.onnx (run)
   ```

4. Do the check on the fp16 build:

   ```
   .venv/bin/firstlight check looped/spec.json looped/builds/fp16_weights.onnx
   ```

   The build passes the check (exit code 0):

   ```
   pass  cosine 1.0000  threshold 0.9999  margin +0.0001  (iteration 2, 10 inputs)
   iteration 1 cosine 1.0000  lowest input cosine 1.0000 (iteration 2)
   output agreement 1.0000 (iteration 2, all positions)  threshold 1.0000  margin +0.0000
   thresholds from looped/spec.json, set on: looped/builds/fp16_weights.onnx (run)
   ```
<!-- ste: end -->

The fp16 build passes a threshold that it set itself. A threshold for real use comes from 10 or more correct
builds (the steps below).

<!-- ste: descriptive -->
A correct build is a real build of your model that your toolchain compiled and that gives correct answers. The
unmodified fp32 graph is not a build: its cosine is 1 by definition, so it sets no threshold. With `--answers`,
`calibrate` runs each build to `limit` and labels it by its accuracy, so a broken build that you give by mistake
does not set the threshold.
<!-- ste: end -->

### The thresholds

QNN at QAIRT 2.45 and 2.51 and TensorRT 10.13.3.9 have default thresholds (see the check below). For another toolchain
version, set the thresholds with these steps.

<!-- ste: procedural -->
1. Make 10 or more builds of your model with your toolchain, at different precisions and with different
   quantizers.
2. Give the builds and the correct answers of the inputs to `firstlight calibrate`. You do this step once for each
   toolchain version. After it, the check needs no labels for a new build:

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
`firstlight check` takes its thresholds from `-t`, then from the `thresholds` that `calibrate` wrote into the spec,
then from the default of the toolchain version recorded with the `--states` file. The defaults are the paper's:
cosine 0.8207 and output agreement 0.7998 for QNN at QAIRT 2.45.0, set on 65 correct phone builds, and cosine
0.8557 and output agreement 0.3850 for TensorRT 10.13.3.9, set on 29 correct L40S builds. QAIRT 2.51.0 has the same
QNN values. On the 9 S24 and S25 builds compiled with it, 4 are correct (cosine 0.8753 or more) and 5 are broken
(0.7697 or less), and no build lies between 0.77 and 0.87; two of the broken maze builds, w8a8 and w8a8_nofuse2,
give bit-identical states and answers
([plan/experiments/qairt_251_threshold.md](plan/experiments/qairt_251_threshold.md)). A default applies to any
model compiled with that toolchain version, but it was set on the paper's models, so `check` prints a note when the
graph of the spec is not one of them (Maze, Sudoku-MLP, Sudoku-attention, DeepThinking maze); `calibrate` sets a
threshold on your own builds. The release must match: another QAIRT version has no default. With `-t`, the agreement threshold comes only from `--agreement`. The last line of
`check` names the source of the thresholds. With no threshold, `check` stops with exit code 2, names the
toolchain version that it found, and gives the `calibrate` command. Thresholds that `calibrate` wrote record the
toolchain and version of the states that set them: `check` exits with code 2 on states of another toolchain or
version, and warns when the spec or the states record none. `-t` skips this comparison. A build fails the check when its cosine is
below the threshold. It also fails when its output agreement is below the agreement threshold, when both runs
give answers. Without `-i`, `check`, `calibrate` and `device` read `inputs.npz` next to the spec.

The formats of the `--states` and `--answers` files are in [docs/reference.md](docs/reference.md#files).

<!-- ste: procedural -->
If a build fails the check, do these steps:

1. Read the cosine after iteration 1 and the lowest cosine of one input. A low cosine after iteration 1 shows that
   the build is wrong from its first iteration. A low cosine for one input shows that some inputs are wrong.
2. Make sure of the result with `--answers`, if you have the correct answers.
3. Make a new build with a different quantizer or a different precision, and do the check again.
<!-- ste: end -->

## Other commands

The energy of an iteration ([docs/energy.md](docs/energy.md)), the paper's pricing
([docs/pricing.md](docs/pricing.md)) and repair ([docs/repair.md](docs/repair.md)) have their own pages.

## In CI

`action.yml` runs the same check in a GitHub workflow and fails the job when the build fails.

## Benchmark

The records in `firstlight/data/` are the benchmark: each build's label and the scores of the paper's signals.
`firstlight replay` reads them and prints the table above.

| File | Builds | Labels: correct, degraded, broken | Fields of the signals |
|---|---|---|---|
| `phone_first_set.json` (`builds`) | 80 phone builds; set the phone thresholds | 65, 3, 12 | `scores`: `cosdist_fp32_s1`, `cosdist_fp32_s2` (1 - cosine), `pred_agree_s1` to `pred_agree_s8` (1 - agreement) |
| `phone_held_out.json` (`rows`) | 72 held-out phone builds | 24, 1, 47 | `phi_s2_H` (cosine), `pred_agree_s1`, `pred_agree_s2`, `pred_agree_s8` (agreement) |
| `gpu_builds.json` (`rows` with a `verdict`) | 50 L40S builds; set the GPU threshold | 29, 5, 16 | `cos_l1`, `cos_l2` (cosine), `agree_loop2` (agreement) |
| `gpu_builds.json` (`rows` with a `verdict`) | 50 held-out A100 builds | 28, 6, 16 | as for the L40S |
| `host_simulation.json` (`rows`) | 15 graphs of the held-out phone builds | | `sim_exact_s8`, the accuracy of the graph simulated on the host |
| `build_census.json` (`rows`) | all 280 builds of the paper, 94 of them broken | 169, 17, 94 | `signals`: the scores above under one set of names ([docs/dataset.md](docs/dataset.md)) |

The label (`label` or `verdict`: `PASS`, `WARN`, `FAIL`) is the paper's rule on the accuracy at the last
iteration: correct at 95% or more of the fp32 model's, broken below 50%, degraded between. To score a detector,
set its threshold at the worst score of a correct build on the set that sets thresholds, and count the broken
held-out builds that pass and the correct ones that fail. [docs/reference.md](docs/reference.md#benchmark) holds a
script of 12 lines that does this for output agreement on the phones and prints
`threshold 0.7998  broken missed 5 of 47  correct flagged 0 of 24`. `firstlight bench file.py:function` does the same for
any function of a build's signals, on the phones and on the A100, and
[docs/dataset.md](docs/dataset.md) gives the schema and the built-in detectors. The records hold scores. The hidden
states after iterations 1 and 2 are public in the Hugging Face dataset
[stevenkolawole/firstlight-raw](https://huggingface.co/datasets/stevenkolawole/firstlight-raw), with the download
steps in [docs/dataset.md](docs/dataset.md#hidden-states).

## Limits

- The cosine sees only a fault that reaches `check_state`. A fault after it, for example in the output head that
  turns the hidden state into `logits`, leaves the cosine at 1.0: one such build passed with cosine 1.0000 and
  solved 11 of 200 inputs, against 193 for the fp32 model. The output agreement that `check` prints on each run
  shows such a fault, `--agreement` fails the build on it, and `--answers` fails a build whose accuracy is broken.
- Degraded builds (50 to 95% of fp32 accuracy) match correct ones in hidden state and pass; `--answers` names
  them.
- ONNX Runtime has no shipped threshold; run `firstlight calibrate` for it. The DeepThinking example
  ([docs/reference.md](docs/reference.md#the-deepthinking-example)) applies the TensorRT threshold to two ONNX
  Runtime builds, whose cosines (0.0558 and 0.9984) lie far on either side of it.
- Output agreement misses some broken builds and catches others. The quickstart build `w8a8_t` is one of the 5
  broken held-out phone builds that it misses. The broken DeepThinking build is far enough from the fp32 model that
  output agreement shows its fault too (0.1749 against 0.9897 for the correct build).

## Citation, credit and licence

```bibtex
@misc{kolawole2026intelligence,
  title  = {Intelligence per Iteration: Auditing the Cost of Looped Models on Edge Devices},
  author = {Kolawole, Steven and Jim, Pearse and Busoye, Opegbemi M. and Smith, Virginia},
  year   = {2026},
  eprint = {2611.39471},
  archivePrefix = {arXiv}
}
```

The example model and its weights are the DeepThinking maze network of Bansal et al., "End-to-end Algorithm
Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking" (NeurIPS 2022): the maze checkpoint
`training-rusty-Tayla` from [aks2203/deep-thinking](https://github.com/aks2203/deep-thinking), under its MIT licence
(`examples/deepthinking_maze/LICENSE-deepthinking`). FirstLight's code is released under the Apache License 2.0
([LICENSE](LICENSE)); its benchmark records in `firstlight/data/` are under CC BY 4.0 ([LICENSE-data](LICENSE-data)).

The Galaxy S25 example's graph is an ONNX export of the checkpoint `sapientinc/HRM-checkpoint-maze-30x30-hard` of
the Hierarchical Reasoning Model by Sapient Intelligence ([sapientinc/HRM](https://github.com/sapientinc/HRM),
Apache-2.0). The checkpoint repository states no license.
