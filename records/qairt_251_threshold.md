# QAIRT 2.51: the QAIRT 2.45 thresholds still separate correct from broken builds

FirstLight's QNN thresholds were set on builds compiled with QAIRT 2.45. To test them on a newer
compiler, nine of the paper's phone builds were compiled again with QAIRT 2.51.0, from the same
quantized models and options; only the compiler version changed. Each build ran 8 iterations on a
Galaxy S25 or S24 through Qualcomm AI Hub. Its label is its accuracy after iteration 8 divided by
the fp32 model's: correct at 0.95 or more, broken below 0.5.

## Results

- **The cosine threshold 0.8207 separates the builds.** The lowest cosine of a correct build is
  0.8753, and the highest of a broken build is 0.7697.
- **QAIRT 2.51 broke a build that 2.45 compiled correctly.** Sudoku-MLP w8a8 solves 0 of 100
  puzzles on both phones under 2.51 (58 for the fp32 model). The check fails it after 2 iterations,
  at cosine 0.2606.
- **Output agreement alone does not separate them.** Three broken Maze builds reach 0.8864, above
  its threshold of 0.7998, because a build copies most maze cells from the input. FirstLight fails
  a build when either signal is below its threshold, and with that rule all nine are classified
  correctly.

Nine builds are a small sample, and none has a cosine between 0.77 and 0.87, so this run does not
place the boundary more precisely.

| Model | Precision | Phone | Label, 2.51 | Cosine, 2.51 | Agreement, 2.51 | Cosine, 2.45 | Label, 2.45 |
|---|---|---|---|---:|---:|---:|---|
| Maze | fp32 | S25 | correct | 1.0000 | 1.0000 | 1.0000 (S24) | correct (S24) |
| Sudoku-MLP | w8a16 | S25 | correct | 0.9987 | 0.9872 | 0.9991 | correct |
| Sudoku-attention | w8a8 | S25 | correct | 0.9892 | 0.9437 | 0.9903 | degraded |
| Maze | w8a8rope16 | S24 | correct | 0.8753 | 0.9700 | 0.8749 | correct |
| Maze | w8a8rope16 | S25 | broken | 0.7681 | 0.8864 | 0.7685 | broken |
| Maze | w8a8 | S25 | broken | 0.7697 | 0.8864 | 0.3851 | broken |
| Maze | w8a8_nofuse2 | S25 | broken | 0.7697 | 0.8864 | 0.7703 | solves 0 of 50 |
| Sudoku-MLP | w8a8 | S24 | broken | 0.2606 | 0.4748 | 0.8214 | correct |
| Sudoku-MLP | w8a8 | S25 | broken | 0.2606 | 0.4748 | 0.8181 | degraded |

Cosine and agreement are read after iteration 2, against the fp32 model on the host.

## Files

- `qairt_251_threshold.json`: each build's label, cosine and agreement, and its accuracy after
  each iteration.
- `qairt_251_threshold.jobs.json`: the AI Hub compile and inference jobs (7 compiles and 72
  inference jobs, run with `qai_hub` 0.59.0).
