# Why 16 Sudoku-MLP cells differ from the research reference

## In short

- The 16 differing cells (of 129,600) come from floating-point rounding that grows over the 16 iterations on a few puzzles whose answer has not settled. They do not come from `host_run`. Measured.
- Plain ONNX Runtime, called directly with no FirstLight code, gives the same 16 cells and the same halting difference (1.4988) as `host_run`. So `host_run` computes what the graph computes. Measured.
- A different graph file, thread count or optimization level, or a 1e-7 relative nudge to the initial state, changes how many cells differ (10 to 16). The reference is one rounding-noise sample of the same chain. Measured.
- The differing cells sit on 4 puzzles (2, 49, 59, 94) at iterations 12, 15 and 16. The halting outputs of those puzzles start to drift at iteration 7 (about 1e-3). Measured.

## At a glance

| Candidate cause | Test | Result |
|---|---|---|
| Reference made with another graph (three-cycle or other export) | Ran `stepc_H1_op13.onnx`, `stepc_H1.onnx` and `stepc_H1_op13_fold.onnx` against the reference | Same 16 cells for the first two, 16 for the fold graph too, same halting difference. The reference file and `stepc_H1.onnx` were both written on Sep 28 at 20:36. Not the cause. Measured. |
| `host_run` itself | Direct ORT loop (the code of `aihub_infer.host_loop`) on the same graph | Same 16 cells, halting difference 1.4988 in both. Not the cause. Measured. |
| Thread count | 1 thread against 4 | 16 cells both, identical halting difference. No effect on this machine. Measured. |
| Graph optimization level | ORT optimization off, 2 threads | 10 cells differ. The count moves, so the result depends on rounding. Measured. |
| Different initial state | Initial state of `init.npz`, with and without a 1e-7 relative random nudge | Nudged run: 15 cells differ from the reference. Measured. |
| ORT version | Here 1.23.2; the reference's version was not recorded | Not tested. Inferred to contribute (other kernels, other rounding). |
| PyTorch instead of ORT | `make_step_assets.py` says the file came from the ORT chain (`aihub_infer.host_loop`) | Not the cause by the script's own text. Not re-run. |
| Near-tie logits | Top-2 logit gap of my run at each differing cell | See below. Mostly not near ties. Measured. |

Top-2 logit gap in my run at the 16 cells: iteration 12 has 3.5e-3, 1.0e-2 and 0.76; iteration 15 has 0.19 to 2.2; iteration 16 has 0.19 to 10.5. Only the first two are near ties. The later cells have large gaps because the hidden state of those puzzles had already moved away from the reference's, so the gap in the reference's own run is a different number. The reference file stores answers, not logits, so its gaps cannot be read. Measured for my run; the reference's gaps are not available.

## Cause and verdict

The looped model keeps changing the answers of puzzles it has not solved (accuracy is 0.68 on both sides). On such puzzles a difference of 1e-7 in the arithmetic grows with each iteration: the halting output differs by 0, then 3e-3 at iteration 7, then 0.08 at 14 and 1.5 at 15. Two correct runs of the same graph on different kernels, thread splits or optimization settings therefore need not agree at the end. Inferred from the pattern above; the noise and optimization tests show the same sensitivity.

`host_run` is correct. It matches direct ONNX Runtime exactly on this graph. For Sudoku-MLP the research reference is a comparison within rounding noise, not a bit-exact target; Sudoku-attn matches exactly because its puzzles settle.

## Appendix: commands and numbers

Reference: `~/workspace/emnlp-26/EdgeTRM/edge/assets/sudoku_mlp/host_fp32.npz`, made by `edge/make_step_assets.py` through `aihub_infer.host_loop` (ORT, CPU, 16 steps, 100 puzzles). Graphs under `h1_exports_unused/sudoku_mlp/`.

- `python plan/experiments/reproduce_references.py sudoku_mlp 100` (task statement): 16 of 129,600 cells, halting difference up to 1.50.
- Direct ORT loop (script kept in the session scratchpad, not in the repo), 4 threads, all optimizations: `stepc_H1_op13.onnx` 16 cells, halting 1.498830795288086, state 1.8234518; `stepc_H1.onnx` identical; `stepc_H1_op13_fold.onnx` 16 cells, same numbers.
- 1 thread: 16 cells, halting 1.498830795288086.
- Optimization off, 2 threads: 10 cells, halting 0.2543, state 0.409.
- 1e-7 relative nudge of the initial state, 2 threads: 15 cells, halting 1.5116, state 0.814.
- 2 threads, all optimizations: 15 cells in the noise run only; no unnudged 2-thread run was made.
- Differing cells, (iteration, puzzle, cell): (12,49,9) (12,59,13) (12,94,28) (15,2,13) (15,59,7) (15,94,2) (15,94,17) (16,2,13) (16,2,63) (16,94,9) (16,94,11) (16,94,22) (16,94,28) (16,94,55) (16,94,62) (16,94,78), all numbered from 1 for iterations and 0 for puzzles and cells.
- Halting difference per iteration, 4 threads: 0 for iterations 1 to 6; 0.003, 0.001, 0.003, 0.021, 0.023, 0.043, 0.035, 0.076, 1.499, 0.308 for iterations 7 to 16.
