# Check on a device

Run two iterations on the target, then compare the saved states against the full-precision
reference. Start with a [model spec](reference.md#model-spec) and a build of its one-iteration
ONNX graph. Run the commands below from the repository root with your Python environment active.

## Qualcomm AI Hub

Install the AI Hub client and [configure your API token](https://workbench.aihub.qualcomm.com/docs/hub/getting_started.html).

```bash
python -m pip install '.[aihub]'
qai-hub configure --api_token API_TOKEN
```

```bash
firstlight device SPEC BUILD -o STATES.npz --device "Samsung Galaxy S25"
```

The default toolchain is QNN. Use `--toolchain tflite` for TFLite. The `.jobs.json` file next to
the states records the AI Hub jobs. Rerun the same command to reuse completed jobs.

## NVIDIA TensorRT

Install the TensorRT extra on the machine with the GPU. Pin TensorRT to 10.13.3.9 to use the shipped
thresholds.

```bash
python -m pip install '.[tensorrt]' 'tensorrt==10.13.3.9'
```

```bash
firstlight device SPEC BUILD -o STATES.npz --toolchain tensorrt --precision fp16
```

On an L40S, the DeepThinking fp16 build passed and the explicit INT8 build failed using TensorRT
10.13.3.9. The run is recorded in `plan/experiments/l40s_int8_check.md`.

## Thresholds for your build

`check` reads the toolchain and version from the states file. For your own model, collect two
iterations from known-good builds compiled with the same toolchain version, then
[calibrate](reference.md#calibrate) before checking a new build.

```bash
firstlight calibrate SPEC --states CORRECT_1.npz CORRECT_2.npz
firstlight check SPEC --states STATES.npz
```

Use at least 10 known-good builds across precisions and quantizers for calibration. Reserve
additional builds to check that the thresholds transfer. A host check with `firstlight check SPEC
BUILD` runs the graph in ONNX Runtime and measures the host execution.

## Galaxy S25 example

In the held-out set, the QNN `w8a8_t` build of HRM Maze solved 0 of 50 mazes on the Galaxy S25.
After two iterations, its hidden-state cosine was 0.7677 against a cutoff of 0.8207. Its output
agreement was 88.65% against a cutoff of 79.98%. The full result is in
`firstlight/data/phone_held_out.json`.

Replay the check on the five inputs bundled in `examples/hrm_maze_s25/`. This example downloads
a [37 MB reference graph](https://huggingface.co/stevenkolawole/firstlight-examples/blob/main/hrm_maze/step.onnx) and uses
recorded states, so it needs no device or AI Hub account.

```bash
python -m pip install '.[examples]'
python examples/hrm_maze_s25/fetch_graph.py
firstlight check examples/hrm_maze_s25/spec.json --states examples/hrm_maze_s25/s25_states.npz
```

Expect `fail` (exit code 1). The five-input cosine is `0.7753`, below the QAIRT 2.45.0 default
of `0.8207`.

The reference graph comes from Sapient Intelligence's
[HRM Maze checkpoint](https://huggingface.co/sapientinc/HRM-checkpoint-maze-30x30-hard).
The [HRM code](https://github.com/sapientinc/HRM) is Apache 2.0. The checkpoint page lists no license.
