# TensorRT on an L40S: the live check

## In short

- On one L40S, the DeepThinking maze example's fp16 build passes the check and its explicit INT8 build fails, both at
  the default thresholds of TensorRT 10.13.3.9, with no `-t` given (measured, Babel job 11363675).
- The INT8 build fails on both signals: cosine 0.0465 against 0.8557, output agreement 0.1840 against 0.3850.
- The run used commit 88bad48 of main.

| Build | Cosine after iteration 2 | Output agreement | Verdict | Exit code |
|---|---|---|---|---|
| fp16 (`step.onnx`) | 1.0000 | above 0.3850 | pass | 0 |
| INT8 (`builds/w8a8_sym.onnx`) | 0.0465 | 0.1840 | fail | 1 |

## How it ran

`plan/experiments/l40s_int8_check.sbatch` on node babel-o5-28, 1 min 57 s in total: two engine builds, 2 iterations on
each of the 10 inputs, then `firstlight check` with no threshold. The defaults came from the 29 correct L40S builds of
the paper (`gpu_builds.json`).

GPU gate: a correctness run at batch 1 by design, so the throughput items do not apply. The card was sampled every
second (99 samples, `l40s_int8_check/power.csv`); the highest reading was 120 W of 350 W at 34% use, as expected for a
short run of small engines (inferred).

## Files

- `l40s_int8_check/dt_l40s_fp16.engine.json` and `dt_l40s_int8.engine.json`: the engine records (TensorRT version,
  GPU, build digest).
- `l40s_int8_check/power.csv`: the power samples.
- The state files (21 MB and 33 MB) and the engines stay on Babel in `~/firstlight_runs/l40s_trt_11363675/`.

## Evidence

From `~/fl_trt_l40s_11363675.out`:

```
pass  cosine 1.0000  threshold 0.8557  margin +0.1443  (iteration 2, 10 inputs)
fail  cosine 0.0465  threshold 0.8557  margin -0.8092  (iteration 2, 10 inputs)  fails on: cosine, output agreement
output agreement 0.1840 (iteration 2, all positions)  threshold 0.3850  margin -0.2010
check exit codes: fp16 0 (want 0), int8 1 (want 1)
AS_EXPECTED
```
