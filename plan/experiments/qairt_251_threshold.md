# qairt_251_threshold: under QAIRT 2.51 the cosine threshold 0.8207 still separates; the agreement threshold does not

## In short

- Nine of the paper's phone builds were compiled again with QAIRT 2.51.0.260929181845, from the same uploaded quantized models and options as the paper's 2.45 compiles. Only `--qairt_version` changed. Each ran 8 iterations on the Galaxy S25 or S24, and its label was measured on the 2.51 build with the paper's rule.
- **Cosine 0.8207 still separates correct from broken builds under 2.51.** The lowest iteration-2 cosine among the 4 PASS builds is 0.8753459597782741. The highest among the 5 FAIL builds is 0.769722439863379. The margin is 0.1056, and the threshold sits inside it.
- **Agreement 0.7998 does not separate them on its own.** The lowest PASS agreement is 0.9437037037037037; the highest FAIL agreement is 0.8863777777777778, above the threshold. Three broken maze builds reach 0.886 because most maze cells are walls and open cells the build copies from the input. The same happened under 2.45: maze w8a8rope16 on the S25 was FAIL at 0.8864. As a second condition after the cosine (fail when either is below its threshold), it misclassifies none of the nine.
- The compiler changed two labels. sudoku_mlp w8a8 was PASS on the S24 under 2.45 (cosine 0.8214, the paper's floor). Under 2.51 it solves 0 of 100 puzzles on both phones, at cosine 0.2606. sudoku_attn w8a8 on the S25 went from WARN (ratio 0.92) to PASS (0.98). Both moves are on the right side of 0.8207.
- Labels: 4 PASS, 5 FAIL, no WARN. The brief asked for about 10 of each. Each build costs 8 inference jobs (the label needs iteration 8) plus a shared compile, so 10 and 10 would take about 170 jobs. This run used 79.

## The nine builds

The label is device exact accuracy after iteration 8 divided by host fp32 exact accuracy after iteration 8 (PASS at 0.95 or more, FAIL below 0.5). The cosine compares `z_H` after iteration 2 on the device with the fp32 host run, averaged over the puzzles. Agreement is the share of answer cells after iteration 2 that equal the host's. All nine compiles report QAIRT 2.51.0.260929181845.

| Task | Precision | Device | 2.51 compile | 2.51 label (ratio) | 2.51 cosine | 2.51 agreement | 2.45 cosine | 2.45 label (ratio) |
|---|---|---|---|---|---|---|---|---|
| maze | fp32 | S25 | j5m1ymey5 | PASS (1.0) | 1.0000 | 1.0000 | 1.0000 (S24) | PASS (1.0), on the S24 |
| sudoku_mlp | w8a16 | S25 | jp8dv1qz5 | PASS (0.9828) | 0.9987 | 0.9872 | 0.9991 | PASS (0.9828) |
| sudoku_attn | w8a8 | S25 | j571342q5 | PASS (0.9804) | 0.9892 | 0.9437 | 0.9903 | WARN (0.9216) |
| maze | w8a8rope16 | S24 | jp4601nq5 | PASS (0.9773) | 0.8753 | 0.9700 | 0.8749 | PASS (0.9545) |
| maze | w8a8rope16 | S25 | jp4601nq5 | FAIL (0.0) | 0.7681 | 0.8864 | 0.7685 | FAIL (0.0) |
| maze | w8a8 | S25 | jgl9rlveg | FAIL (0.0) | 0.7697 | 0.8864 | 0.3851 | FAIL (0.0) |
| maze | w8a8_nofuse2 | S25 | jpx8249j5 | FAIL (0.0) | 0.7697 | 0.8864 | 0.7703 | not labelled; exact 0 at iteration 8 |
| sudoku_mlp | w8a8 | S24 | jgdyl3nkg | FAIL (0.0) | 0.2606 | 0.4748 | 0.8214 | PASS (1.0517) |
| sudoku_mlp | w8a8 | S25 | jgdyl3nkg | FAIL (0.0) | 0.2606 | 0.4748 | 0.8181 | WARN (0.9483) |

## What the run shows

- The cosine threshold holds with room on both sides. The nearest PASS build is maze w8a8rope16 on the S24 at 0.8753. The nearest FAIL build is maze w8a8 at 0.7697. The default of 0.8207 is 0.055 below the first and 0.051 above the second.
- QAIRT 2.51 broke a build that 2.45 compiled correctly. sudoku_mlp w8a8 drops from 58 correct puzzles on the host to 0 on both phones, and the check catches it at iteration 2 (cosine 0.26). Under QAIRT 2.50 the research tree recorded a similar fault: the `z_L_out` carry was compiled with a zero point of 0 and clipped (`EdgeTRM/tools/aihub_move_qairt250.py`). This run did not check whether 2.51 has the same cause.
- Under 2.51, maze w8a8 and maze w8a8_nofuse2 give identical states and answers, down to the last bit. Maze w8a8's cosine rose from 0.385 to 0.770, but the build still solves 0 of 50 mazes.
- One threshold set on 2.45 transferred to 2.51 on these nine builds. Nine builds are a small sample. The margin of 0.1056 is wide, but no build fell between 0.77 and 0.87, so this run cannot place the boundary more precisely.
- The agreement threshold is not a test by itself on maze, under either version. FirstLight uses it only as an extra condition for failing a build, and in that role it caused no error here.

## Checks before the numbers

- The host fp32 runs on the laptop (ONNX Runtime, 4 cores, `nice -n 15`) give the same answers as the paper's host records (`host_fp32.npz`) at every cell and every iteration, for all three tasks. Host exact accuracy after iteration 8 is 0.88 for maze, 0.58 for sudoku_mlp and 0.51 for sudoku_attn.
- The scorer, run on the paper's own 2.45 device predictions, reproduces `exact_ratio_s8` and the iteration-2 agreement of `phone_first_set.json` for every row that has one (columns `ratio_245_rescored` and `agreement_245_rescored` in `qairt_251_threshold.json`).
- Smoke run: sudoku_mlp w8a16 on the S25 (expected PASS) and maze w8a8 on the S25 (expected FAIL), 2 iterations each. Their jobs were then reused for iterations 1 and 2 of the full run.

## Evidence

- Script: `plan/experiments/qairt_251_threshold.py` (stages `compile`, `host`, `device`, `score`). Results: `plan/experiments/qairt_251_threshold.json`. Job IDs: `plan/experiments/qairt_251_threshold.jobs.json`, which holds each compile with its account, source model, 2.45 compile and the old and new options, and each row's device job record. The device states (2.4 GB) are in `qairt_251_threshold_work/`, not in git.
- Sources and compiles (account, source model, 2.45 compile, then 2.51 compile):
  - sudoku_mlp w8a16: acct2, mn1lgg3pq, jgk2w1oyg, then jp8dv1qz5
  - sudoku_mlp w8a8: acct2, mq9yjjxrn, jgjr6917p, then jgdyl3nkg
  - sudoku_attn w8a8: acct2, mnwvrryrq, j5qlxnz7p, then j571342q5
  - maze w8a8: acct2, mng2553om, jgly9doe5, then jgl9rlveg
  - maze w8a8rope16: acct2, mq808ovpn, jgzlzmjz5 (no pin; 2.45 by date), then jp4601nq5
  - maze w8a8_nofuse2: acct2, mno4yezvm, jp1n94e7g, then jpx8249j5
  - maze fp32: acct3, mq33zxvkq, jgzllkxx5 (no pin; 2.45 by date), then j5m1ymey5
- 2.51 options: `--target_runtime qnn_dlc --quantize_io --qairt_version 2.51`; fp32 has no `--quantize_io`, as in the paper.
- Inference jobs, iterations 1 to 8:
  - maze_fp32_S25: j5qxoyrmp, j57134n95, jp3l27wlp, jg97e7e85, j5w0nv8zp, jpeqmmj1p, jgk1x71op, j57mrjxv5
  - sudoku_mlp_w8a16_S25: jgnd8kxrp, jp2qneoqp, jgdyl3ekg, jprmj04eg, jp8dvk685, jp8dv9dx5, j57mrl695, jgk1xd8np
  - sudoku_attn_w8a8_S25: jgnd8n3mp, jg97eqml5, jgj9nn2ep, jgox63vqg, jgz6d8q45, jp3d062xg, j5qnqldo5, jgz6dz4k5
  - maze_w8a8rope16_S24: jpe03zw0g, jgj64318p, jp460z2v5, jp0w04d05, jpv8kzzkg, jg9rnxxwg, jgz6dmxk5, jgldmyn25
  - maze_w8a8rope16_S25: jg97emyv5, jp1kx1l7g, jgdyl9meg, jp0w02kn5, jp19z7w25, jp3d06lng, j56x48d05, jpeqm6y1p
  - maze_w8a8_S25: jgzqknvkg, jp8dv1do5, j5w0n72jp, jp2qnwj4p, jgdylkkrg, jgldmmz85, jpyl34ml5, j56x4dr65
  - maze_w8a8_nofuse2_S25: j5w0n73jp, jp3l27qzp, jg97ev4m5, jp19zye75, jp19zqon5, jprr3w19p, jpeqmzxvp, jgz6dz2z5
  - sudoku_mlp_w8a8_S24: jgj64728p, j5qxolw4p, jgzqk1j4g, j5m7xx7w5, jgj9n0vxp, jpeqm808p, jgk1x8myp, j56x48ev5
  - sudoku_mlp_w8a8_S25: jpvyxdrmp, jp1kxj68g, jp4607d25, jgn4vvmqp, jg9rnwwwg, jgk1xoq2p, jgldmlqm5, jgox6rrqg
- Jobs used: 7 compiles and 72 inference jobs, 79 in all. Run on 2026-12-04 with qai_hub 0.59.0.
- Device exact accuracy after each iteration (2.51):
  - maze fp32 S25: 0, 0.12, 0.80, 0.86, 0.88, 0.88, 0.88, 0.88
  - maze w8a8rope16 S24: 0, 0.02, 0.40, 0.74, 0.90, 0.88, 0.88, 0.86
  - sudoku_mlp w8a16 S25: 0.01, 0.02, 0.27, 0.35, 0.44, 0.52, 0.55, 0.57
  - sudoku_attn w8a8 S25: 0, 0, 0.05, 0.27, 0.37, 0.42, 0.48, 0.50
  - The five FAIL builds: 0 after every iteration.
- Summary line of `score`: PASS n 4, cosine 0.8753459597782741, agreement 0.9437037037037037; FAIL n 5, cosine 0.769722439863379, agreement 0.8863777777777778; margin cosine 0.10562351991489516, agreement 0.05732592592592589; separates cosine true, agreement false.
- The 2.45 comparison columns come from `EdgeTRM/results/devices/e3_gate_phi_step2.json` (`s2_fp32_H`, `vv`) and `firstlight/data/phone_first_set.json` (`exact_ratio_s8`, 1 minus `pred_agree_s2`). The 2.45 sudoku_mlp w8a8 S24 row is the acct3 chain (compile jp8eev7op); its 2.51 rebuild is compiled from the acct2 upload of the same precision, mq9yjjxrn.
