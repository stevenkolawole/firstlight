# Check on a device

`firstlight device` runs a build on a phone through Qualcomm AI Hub for 2 iterations and writes the file that
`check --states` reads. The toolchain is QNN (`--toolchain qnn`, the default) or TFLite (`--toolchain tflite`).
With `--toolchain tensorrt` it builds the graph with TensorRT on the GPU of this computer
([On an NVIDIA GPU](#on-an-nvidia-gpu)).

## A broken Maze build on a Galaxy S25

The build is `w8a8rope16`, the w8a8 HRM Maze build with its rotary embedding at 16 bits (the paper's procedure
section calls it "a w8a8 Maze build with its rotary embedding at 16 bits"). On the Galaxy S25 it solves 0 of 50
mazes, yet after iteration 2 its answers agree with the fp32 model's at 88.6% of the positions. Output agreement
passes it, and the cosine fails it.

| 50 mazes, Galaxy S25, QNN | Value | Threshold | Verdict | Source |
|---|---|---|---|---|
| Cosine after iteration 2 | 0.7685 | 0.8207 | fail | live run, inference jobs j571164v5 and jprmm977g |
| Cosine after iteration 2 | 0.7685 | 0.8207 | fail | paper record, acct2 chain (`e3_gate_phi_step2.json`) |
| Output agreement after iteration 2 | 0.8864 | 0.7998 | pass | live run, and the paper record of the same chain |
| Mazes solved at iteration 8 | 0 of 50 | | broken | paper record, acct2 chain |
| Time per iteration | 17.595 ms, 18.145 ms | | | live run, `estimated_inference_time` of each inference job |
| Time per iteration | 17.753 ms | | | paper record, profile job j5qlxnvmp |

The live run (2026-12-01) ran the compiled model of compile job `jp1nk97kg` (QAIRT 2.45.0) again. The paper's
0.77 is the 0.7685 of the acct2 chain, another compile of the same graph. The thresholds are the paper's: 0.8207 is
the lowest cosine of the 65 correct builds of the first phone set under QAIRT 2.45, and 0.7998 is their lowest
output agreement (`firstlight/data/phone_first_set.json`, `pred_agree_s2`). The check reads 2 iterations, a quarter
of the 8 of the spec's `limit` that give the accuracy.

This build is in the first phone set, so it is not part of the held-out result. In the held-out set, output
agreement misses a second S25 Maze build, `w8a8_t` (per-tensor 8-bit weights): cosine 0.7677 and output agreement
0.8865 on 50 mazes, 0 of 50 solved (`firstlight/data/phone_held_out.json`). Its recorded states for 5 mazes are in
`examples/hrm_maze_s25/s25_states.npz`.

<!-- ste: procedural -->
To run the `w8a8rope16` build on the device again, do these steps:

1. Download the fp32 graph from Hugging Face into the example folder:

   ```
   .venv/bin/pip install -e '.[examples]'
   .venv/bin/python examples/hrm_maze_s25/fetch_graph.py
   ```

2. Run 2 iterations of the compiled model of `jp1nk97kg` on the 50 mazes:

   ```
   .venv/bin/firstlight device examples/hrm_maze_s25/spec.json examples/hrm_maze_s25/step.onnx \
       -i examples/hrm_maze_s25/inputs_50.npz -o examples/hrm_maze_s25/device/s25_w8a8rope16.npz \
       --device "Samsung Galaxy S25" --compile-job jp1nk97kg
   ```

   The file `examples/hrm_maze_s25/device/s25_w8a8rope16.jobs.json` holds the jobs of the live run. Thus the
   command uses these jobs and starts no job:

   ```
   compile job jp1nk97kg  qnn 2.45.0.260326154327 for Samsung Galaxy S25
   iteration 1: 17.595 ms on the device, qnn 2.45.0.260326154327  (inference job j571164v5)
   iteration 2: 18.145 ms on the device, qnn 2.45.0.260326154327  (inference job jprmm977g)
   ```

3. Do the check on the states of the device:

   ```
   .venv/bin/firstlight check examples/hrm_maze_s25/spec.json -i examples/hrm_maze_s25/inputs_50.npz \
       --states examples/hrm_maze_s25/device/s25_w8a8rope16.npz -t 0.8207 --agreement 0.7998
   ```

   The build fails the check (exit code 1):

   ```
   fail  cosine 0.7685  threshold 0.8207  margin -0.0522  (iteration 2, 50 inputs)  fails on: cosine
   iteration 1 cosine 0.8204  lowest input cosine 0.5982 (iteration 2)
   output agreement 0.8864 (iteration 2, all positions)  threshold 0.7998  margin +0.0866
   ```
<!-- ste: end -->

<!-- ste: procedural -->
To do the check on the recorded states of the `w8a8_t` build without an AI Hub account, do these steps:

1. Download the fp32 graph, as in step 1 above.
2. Do the check:

   ```
   .venv/bin/firstlight check examples/hrm_maze_s25/spec.json \
       --states examples/hrm_maze_s25/s25_states.npz -t 0.8207 --agreement 0.7998
   ```

   The build fails the check (exit code 1):

   ```
   fail  cosine 0.7753  threshold 0.8207  margin -0.0454  (iteration 2, 5 inputs)  fails on: cosine
   iteration 1 cosine 0.8128  lowest input cosine 0.7420 (iteration 2)
   output agreement 0.8998 (iteration 2, all positions)  threshold 0.7998  margin +0.1000
   ```
<!-- ste: end -->

## Your own build

The example is the tiny looped model, h_out = tanh(W h + U x). The default thresholds apply to any model that
is compiled with their toolchain version, but they were set on the paper's models, and `check` prints a note when
the graph is not one of them. To set thresholds on this model, use `calibrate` on a build that you know is correct.

<!-- ste: procedural -->
1. Install the AI Hub client and write your AI Hub account file. Get the API token from the settings page of AI
   Hub:

   ```
   .venv/bin/pip install -e '.[aihub]'
   .venv/bin/qai-hub configure --api_token API_TOKEN
   ```

   To use a different account file, set `QAIHUB_CLIENT_INI` to its path.

2. Copy the example folder to a working folder. `calibrate` writes into the spec file, and the copy keeps the
   example in the repository unchanged:

   ```
   cp -r examples/tiny_looped tiny
   ```

3. Run 2 iterations of the build on the device:

   ```
   .venv/bin/firstlight device tiny/spec.json tiny/step.onnx -o tiny/s25_qnn.npz --device "Samsung Galaxy S25"
   ```

   The command compiles the build in one AI Hub job. Then it runs one inference job for each iteration. It gives
   the time of each iteration on the device:

   ```
   compile job jgl9qn8eg  qnn 2.51.0.260929181845 for Samsung Galaxy S25
   iteration 1: 0.040 ms on the device, qnn 2.51.0.260929181845  (inference job jpvyn3m7p)
   iteration 2: 0.043 ms on the device, qnn 2.51.0.260929181845  (inference job jp8dkokz5)
   ```

4. Set the thresholds from the fp16 build, which is correct:

   ```
   .venv/bin/firstlight calibrate tiny/spec.json tiny/builds/fp16_weights.onnx
   ```

   With one build, `calibrate` gives two warnings and the threshold 0.9999.

5. Do the check on the states of the device:

   ```
   .venv/bin/firstlight check tiny/spec.json --states tiny/s25_qnn.npz
   ```

   The build passes the check (exit code 0):

   ```
   pass  cosine 1.0000  threshold 0.9999  margin +0.0001  (iteration 2, 10 inputs)
   iteration 1 cosine 1.0000  lowest input cosine 0.9999 (iteration 2)
   output agreement 1.0000 (iteration 2, all positions)  threshold 1.0000  margin +0.0000
   thresholds from tiny/spec.json, set on: tiny/builds/fp16_weights.onnx (run)
   ```

6. If `firstlight device` stops before the end, run the same command again. The file `tiny/s25_qnn.jobs.json`
   keeps the id of each AI Hub job. The second run uses the jobs that finished. It starts a job again only if the
   job failed.
<!-- ste: end -->

<!-- ste: descriptive -->
The host gives the hidden state that the device returned after iteration 1 to the job of iteration 2. When the
compiled model takes an input as an integer type, the host quantizes the input with the scale and the zero point
of the compiled model. The host dequantizes an integer output in the same way. The time of an iteration is the
`estimated_inference_time` of the profile of its inference job. `examples/tiny_looped/device/` holds the files of
the tiny run and of a TFLite run at 0.044 ms and 0.046 ms for each iteration.
<!-- ste: end -->

## On an NVIDIA GPU

`firstlight device --toolchain tensorrt` builds the graph with TensorRT on the GPU of the computer that runs it,
runs 2 iterations, and writes the same states file as the AI Hub run. Status: the tests run it against a fake
TensorRT on the host, and it ran live on an L40S: the fp16 build of the DeepThinking maze passed the check and its
explicit INT8 build failed it, at the default thresholds of TensorRT 10.13.3.9
([plan/experiments/l40s_int8_check.md](../plan/experiments/l40s_int8_check.md)). This section quotes no output.

<!-- ste: procedural -->
1. Install TensorRT and cuda-python:

   ```
   .venv/bin/pip install -e '.[tensorrt]' 'tensorrt==10.13.3.9'
   ```

   The default thresholds of `check` apply only to TensorRT 10.13.3.9.

2. Run 2 iterations of the fp16 build of the DeepThinking example on the GPU:

   ```
   .venv/bin/firstlight device examples/deepthinking_maze/spec.json examples/deepthinking_maze/step.onnx \
       -o dt/l40s_fp16.npz --device L40S --toolchain tensorrt --precision fp16
   ```

   The command builds the engine file `dt/l40s_fp16.engine`. If the GPU name does not contain the text of
   `--device`, the command stops.

3. Do the check on the states of the GPU:

   ```
   .venv/bin/firstlight check examples/deepthinking_maze/spec.json --states dt/l40s_fp16.npz
   ```

   With TensorRT 10.13.3.9, `check` uses the default threshold 0.8557 and the output agreement threshold 0.3850.

4. To run the explicit INT8 build, replace `step.onnx` with `builds/w8a8_sym.onnx` and `fp16` with `int8`. Write
   the states to a different file. In the paper, each explicit INT8 build on the L40S and the A100 is broken.

5. If the command stops before the end, run the same command again. The file `dt/l40s_fp16.engine.json` keeps the
   TensorRT version, the GPU name, the precision, and the digest of the graph. The second run uses the engine file.
   If one of these items is different, the command stops.
<!-- ste: end -->

<!-- ste: descriptive -->
The precision `fp32` sets no precision flag. The precision `fp16` sets the FP16 flag. The precision `int8` sets the
INT8 flag and the FP16 flag, as the `qdq_fp16` builds of the paper. For `int8`, the graph must have QuantizeLinear
nodes. FirstLight does not calibrate an implicit INT8 build. TF32 is off in each build.

To run an engine file that you built, give `--engine FILE` in place of `--precision`. Then BUILD gives only the
names. The time of an iteration is the median time of one run of the engine for one input. This time does not
include the copies to and from the host.
<!-- ste: end -->

## Limits

- 0.8207 and 0.7998 were set on the paper's phone builds, compiled with QAIRT 2.45, and are the default thresholds
  of `check` for QAIRT 2.45.0. They apply to `jp1nk97kg`, which is QAIRT 2.45. They are also the default for QAIRT
  2.51.0, the version AI Hub compiled with on 2026-12-04 (the evidence is in the README, under "The check"). A build
  of another QAIRT version has no default, so set its thresholds with `calibrate`.
- TFLite has no threshold, and AI Hub gives no toolchain version for a TFLite compile job. To check a TFLite build,
  give the states of TFLite builds that you know are correct to `firstlight calibrate SPEC --states FILE ...`.
  Then do the check with the thresholds that it sets.
- `--compile-job` takes a job of your own AI Hub account. `jp1nk97kg` belongs to the authors' account, so step 2
  of the Maze procedure runs only there. On another account, compile the build with `firstlight device`.
- An engine file runs only with the TensorRT version and the GPU type that built it. On a different GPU type, build
  the graph again with `firstlight device`.
- The Maze graph is an ONNX export of the HRM checkpoint of Sapient Intelligence
  ([sapientinc/HRM-checkpoint-maze-30x30-hard](https://huggingface.co/sapientinc/HRM-checkpoint-maze-30x30-hard);
  HRM code Apache-2.0). The checkpoint repository states no license.
