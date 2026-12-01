# Check on a device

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

## A broken build on a phone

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
