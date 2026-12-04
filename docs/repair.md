# Repair

Repair runs more iterations of the fp32 graph after the run of a build that failed the check. `firstlight repair`
reads the state that the device gave after its last iteration, runs K more iterations of the graph of the spec in
fp32 under ONNX Runtime on the host, one input at a time, and gives the accuracy after each of them.

Status: tested against a fake AI Hub (`tests/test_aihub.py::test_repair_continues_the_device_run_in_fp32`). The
repair of the broken S25 Maze build ran live: the device iterations ran on a Galaxy S25 through AI Hub, and 5 fp32
iterations on the host brought it from 0 to 44 of 50 mazes (88%), as in the paper. The record is
[plan/experiments/s25_maze_repair.md](../plan/experiments/s25_maze_repair.md).

<!-- ste: procedural -->
1. Run the build on the device to the limit of the spec. `--iterations` is the number of iterations on the device:

   ```
   firstlight device SPEC BUILD -o STATES.npz --device "Samsung Galaxy S25" --iterations LIMIT
   ```

2. Run K fp32 iterations from the state after the last iteration of the device:

   ```
   firstlight repair SPEC --states STATES.npz -k K --answers ANSWERS.npz -o REPAIRED.npz
   ```

   With `--answers`, the command gives the accuracy of the device run, then the accuracy after each fp32
   iteration:

   ```
   device, LIMIT iterations: S of N correct
   fp32 iteration 1: S of N correct
   ```

   With `-o`, the command writes the answers after each fp32 iteration to the file, in the array `predictions`.
<!-- ste: end -->

## Requirements

- The states file must hold the state after the last iteration, one array for each tensor of the hidden state of
  the spec. `firstlight device` writes these arrays. The states files of the examples hold only the check state
  after iterations 1 and 2, so `repair` stops with an error on them.
- `--iterations` applies only to the AI Hub toolchains (`qnn` and `tflite`). With `--toolchain tensorrt`,
  `firstlight device` refuses it.
- The graph must give `logits`, because the answers come from them.
- `firstlight.repair` gives the same result from Python, with the states and the inputs as arrays.
