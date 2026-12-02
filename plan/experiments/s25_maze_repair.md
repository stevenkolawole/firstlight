# s25_maze_repair: 5 fp32 iterations take the broken S25 Maze build to 88%

## In short

- The paper's repair result reproduces exactly. The S25 Maze build w8a8rope16 solves 0 of 50 mazes on the Galaxy S25. After 5 fp32 iterations it solves 44 of 50 (88%), the paper's number.
- The device part ran live on AI Hub from the recorded compile job jp1nk97kg; nothing was compiled or quantized again. Every device answer, halting sign and exit iteration matches the paper's chain record.
- The fp32 iterations ran under ONNX Runtime on the laptop CPU. The paper ran them on the phone. All 6 points of the paper's curve match, and so does each maze's outcome.
- `procedure.tex` prices repair as 2 device iterations plus 5 fp32 iterations (about 260 ms). Repair straight after the 2-iteration check reaches 86% (43 of 50), not 88%. The 88% follows the full device run. The paper is not edited; this needs Steven's call.
- A proposed interface is on branch `repair`, not merged: `firstlight device ... --iterations 16`, then `firstlight repair SPEC --states RUN.npz -k 5 --answers ANSWERS.npz`.

## Mazes solved out of 50, after each fp32 iteration

| Start of the fp32 iterations | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| The paper (fp32 build on the phone, `fin_curve`) | 2 | 30 | 39 | 43 | 44 | 44 |
| This run, the paper's exit rule (8 mazes leave after iteration 6, 42 after 16) | 2 | 30 | 39 | 43 | 44 | 44 |
| This run, every maze after device iteration 16 | 2 | 30 | 39 | 43 | 44 | 43 |
| This run, every maze after device iteration 2 (straight after the check) | 0 | 21 | 39 | 41 | 43 | 43 |

The paper's protocol (`EdgeTRM/tools/aihub_ctl.py`) runs the build for at most 16 iterations. It reads the halting head after iterations 6, 9, 12 and 15, and a maze leaves when `q_halt` is above 0. Every maze then gets the fp32 iterations. The target is the fifth point.

## What the device run measured

- All 16 iterations of the build solve 0 of 50 mazes, as in the paper.
- After each of the 16 iterations, the answers equal the paper chain's answers at every cell of every maze still running. The halting signs also agree everywhere.
- The exit iterations are the same as the paper's: 8 mazes after iteration 6, 42 at the cap of 16.
- Each iteration takes 17.4 to 18.1 ms on the device, against the paper's 17.753 ms.
- The laptop fp32 answers equal the paper's phone fp32 answers at 99.99% or more of the cells, after every fp32 iteration.

## The proposed interface (Steven approves before merge)

- `firstlight device` takes `--iterations N` (default 2, at least 2). The states file keeps `iteration_1`, `iteration_2` and the first two rows of `predictions` for `check`. It adds the state after the last iteration under each state's name, the answers after every iteration, and `halt`. A longer run uses the jobs of a shorter run with the same job file.
- `firstlight repair SPEC --states RUN.npz -k K [--answers A.npz] [-o OUT.npz]` runs K fp32 iterations from that state under ONNX Runtime. It prints the solved count after each, and writes the answers with `-o`. The library call is `firstlight.repair(spec, states, inputs, K, answers, threads)`.
- The interface has no exit rule. On the S25 that costs nothing at the fifth iteration (44 either way), but one maze less at the sixth.
- Not built: fp32 iterations on the device itself, which is what the paper did. The repair here runs on the host.

## Evidence

- Device jobs (acct3, Galaxy S25, QAIRT 2.45.0.260326154327): compile jp1nk97kg (recorded, reused). Inference j571164v5 and jprmm977g (iterations 1 and 2, recorded, reused), then jgndjmekp, jp1krw67g, jprmz27kg, jp2q2lxmp, jgo7j3eq5, j569kn0n5, jgkwjyxog, j5m1jzm95, j5qxj2jep, j569k3e75, jp3ly44lp, j571qj7v5, jgkwjl4ng, j5m1jw095 (iterations 3 to 16, new, 2026-12-02). Record: `plan/experiments/s25_maze_repair.jobs.json`.
- Time per iteration (ms, `estimated_inference_time`): 17.595, 18.145, 17.57, 17.49, 17.744, 17.424, 17.477, 17.571, 17.589, 17.997, 17.858, 17.849, 17.778, 17.637, 17.91, 17.396.
- Script: `plan/experiments/s25_maze_repair.py` (stages `device` and `finish`). Results: `plan/experiments/s25_maze_repair.json`. The device states (190 MB each) are in `s25_maze_repair_work/`, not in git.
- Paper record: `EdgeTRM/results/devices/ctl/maze/infer/ctl_w8a8rope16-fp32_Samsung_Galaxy_S25_acct3.readout.npz` and `e5_phone_ctl.json` 'S25/maze' (fin_curve 0.04, 0.6, 0.78, 0.86, 0.88, 0.88; fp32 compile jgnzd4kmg on the phone).
- Labels: `EdgeTRM/edge/assets/maze/puzzles_0_50.npz` `labels`. These are the same 50 mazes as `examples/hrm_maze_s25/inputs_50.npz`, and the same labels as the paper record's `lab`. A maze is solved when all 900 cells are right.
- CLI check: `firstlight repair examples/hrm_maze_s25/spec.json -i examples/hrm_maze_s25/inputs_50.npz --states .../dev16.npz -k 5 --answers answers.npz` printed "device, 16 iterations: 0 of 50 correct" and "fp32 iteration 5: 44 of 50 correct". It took 77 s with 4 cores and a 0.49 GB peak.
- Tests: 5 new tests in `tests/test_aihub.py` (more iterations keep the last state, a longer run reuses jobs, fewer than 2 refused, repair continues the run in fp32, a states file without the state is named). All 5 fail on main.
