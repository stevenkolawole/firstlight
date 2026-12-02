# Energy of one Sudoku-MLP iteration on an L40S, measured with `firstlight energy`

## In short

- `firstlight energy` measured 104.2 mJ per iteration for the paper's fp16 Sudoku-MLP graph at batch size 1 on one
  L40S, against the paper's 119.1 mJ: 12.5% lower, outside the target's 3% tolerance. The target does not reproduce,
  so `l40s_iteration_energy` stays open in `plan/progress.yaml` (measured, Babel job 11363828).
- The time per step matches the paper within 1% (1.592 ms against 1.606 ms). The card drew less power: 196.4 W
  against 222.4 W (measured).
- The paper's own engine file, run through the same command on the same card, gives 313.46 mJ per step, within 0.3%
  of the FirstLight build's 312.67. So the gap is not in the engine or in the loop (measured).
- A heated card does not close the gap. After 5 min of the fp32 build at 270 W (the paper's order), the fp16
  build gave 102.3 mJ per iteration at 50 to 56 °C, no higher than cold (measured, Babel job 11364254). The
  explanation that heat raised the paper's number is rejected for the temperatures this card reached; the paper's
  card ran at 65 to 77 °C, which these cards did not reach.
- The gap is the same in fp32: 702 mJ per step here against the paper's 854, at 2.60 against 2.70 ms per step. The
  paper's card drew more power for the same work at every precision and idled at 86 W against 31 to 34 W here, so
  the remaining explanation is that card itself (inferred; not tested).
- The paper's own five windows span 117.0 to 127.4 mJ per iteration, wider than the 3% tolerance.

| Run | Repeat | mJ per step | mJ per iteration (step / 3) | ms per step | Mean W |
|---|---|---|---|---|---|
| FirstLight build (fp16) | 1 | 303.62 | 101.2 | 1.593 | 190.6 |
| FirstLight build (fp16) | 2 | 312.67 | 104.2 | 1.592 | 196.4 |
| FirstLight build (fp16) | 3 | 314.28 | 104.8 | 1.592 | 197.4 |
| Paper's engine file | 1 | 312.88 | 104.3 | 1.586 | 197.3 |
| Paper's engine file | 2 | 313.73 | 104.6 | 1.586 | 197.9 |
| Paper's engine file | 3 | 313.46 | 104.5 | 1.586 | 197.6 |
| Paper (median of 5 windows) | | 357.26 | 119.1 | 1.606 | 222.4 |

After a heat soak (job 11364254, another L40S, node babel-q9-28): 5 min of the fp32 build first, then the two fp16
engines at once. °C is the card's temperature over the repeats, from `l40s_iteration_energy_heat/power.csv`.

| Run | Repeat | mJ per step | mJ per iteration (step / 3) | ms per step | Mean W | °C |
|---|---|---|---|---|---|---|
| fp32 build (the soak) | 1 | 677.31 | 225.8 | 2.597 | 260.8 | 45 to 58 |
| fp32 build (the soak) | 2 | 702.15 | 234.1 | 2.600 | 270.0 | 58 to 61 |
| fp32 build (the soak) | 3 | 707.35 | 235.8 | 2.602 | 271.9 | 61 to 62 |
| FirstLight build (fp16) | 1 | 309.96 | 103.3 | 1.574 | 197.0 | 56 to 54 |
| FirstLight build (fp16) | 2 | 306.94 | 102.3 | 1.574 | 195.0 | 54 to 52 |
| FirstLight build (fp16) | 3 | 306.67 | 102.2 | 1.574 | 194.9 | 52 to 51 |
| Paper's engine file | 1 to 3 | 298.67 to 299.19 | 99.6 (median) | 1.578 | 189.3 | 50 to 51 |
| Paper, fp32 (median of 5) | | 853.98 | 284.7 | 2.701 | 316.2 | |
| Paper, fp16 (median of 5) | | 357.26 | 119.1 | 1.606 | 222.4 | 65 to 77 |

## What one iteration is

FirstLight counts one call of the build as one iteration, as `firstlight device` and the pricing records do
(`pricing.json` keeps the paper's L40S anchor as 357.26 mJ per step). The paper's graph, `stepc_dyn_H3.onnx`, is one
supervision step of Sudoku-MLP, which updates `z_H` three times. The paper's figure divides the energy of a step by
3 (`EdgeTTC_MLSys/scripts/iteration_cost_table.py`, `PER_CALL` default 3), so 357.26 mJ per step becomes 119.09 mJ per
iteration. `firstlight energy` therefore prints about 313 mJ for this graph, and this record divides by 3 to compare.
Steven decides whether the command should take a number of iterations per call; it does not now.

## How the paper measured it

The harness is `EdgeTRM/e1_energy.py`, stage `energy`, configuration `trt_fp16_b1_fixed` (Babel job 10567771, node
babel-q5-20, 2026-09-25). Its run and this one compare as follows.

| Item | Paper | `firstlight energy` |
|---|---|---|
| Graph | `stepc_dyn_H3.onnx`, engine built with a batch-1 profile | the same file with its batch axis fixed at 1 |
| Engine flags | fp16, TF32 off, optimization level 3, 4 GB workspace, timing cache | fp16, TF32 off, TensorRT defaults otherwise |
| Counter | NVML total energy, before and after each window | the same |
| Warm-up | 10 s of the same work | 10 s of the same work |
| Length | 5 windows of at least 60 s, median | 3 repeats of 37,500 steps (about 60 s), median |
| Unit of work | 16 steps per puzzle from the start state, 1,000 puzzles in turn | 16 steps per puzzle (the spec's limit), 100 puzzles in turn |
| Host waits | one per puzzle (the answer check reads the GPU) | one per puzzle |
| Copies per puzzle | puzzle and start state copied on the GPU | none: all inputs and start states go to the GPU once |
| Idle subtracted | no, for the 119 mJ (the record also keeps a value with idle subtracted) | no |
| Card before the run | after eager, CUDA-graph and TensorRT fp32 runs on the same card, 65 to 77 °C | idle, 29 to 34 °C |

The paper's engine run shows that the graph pinning, the build flags and the loop do not explain the gap: both
engines give the same energy and time within 0.4%. The puzzle count does not change the work of a fixed 16-step run
(inferred).

## The card

The paper's card idled at 84.5 to 88.8 W before its runs. This card idled at a median of 34.6 W (minimum 33.6 W) at
210 MHz, and reached 54 °C under load. In the paper's run the power fell from 237.4 W to 218.9 W as the card cooled
from 77 °C to 67 °C, over five windows at the same clock (2,520 MHz) and the same time per step. Power that falls with
temperature at a fixed clock and fixed work is leakage, so a cooler card draws less for the same work (inferred).
This run's power rose from 186.7 W to 197.4 W as the card warmed from 42 °C to 54 °C (measured, `power.csv`).

The heat soak tested this. The paper's harness ran TensorRT fp32 for 5 windows of 60 s right before its fp16
windows; job 11364254 ran the fp32 build for 5 min the same way. The card went from 29 °C at 32 W idle to 62 °C at
272 W, and the fp16 repeats right after ran at 51 to 56 °C. The fp16 energy was 306.94 mJ per step, 1.8% below the
cold run, and the paper's engine gave 298.82 (measured). So heat to these temperatures does not raise the energy,
and the heat explanation is rejected for them. This card cooled to 51 °C within 3 min under the fp16 load, so the
paper's 65 to 77 °C was not reproduced; the paper's card may cool worse (inferred).

The fp32 run shows the same gap: 702.15 mJ per step against the paper's 853.98 (18% lower) at nearly the same time
per step. Both cards here idled at 31 to 34 W, the paper's at 84.5 to 88.8 W. The remaining explanation is that the
paper's card, or its node, draws more power at the same clock and work (inferred). A run pinned to the paper's node,
babel-q5-20, would test it. On 2026-12-02 that node (8 L40S cards, features L40S, avx512f, VRAM_48GB) was held whole
by one job (11340086, all 8 GPUs, 1 day 19 h left), so the pinned run was not submitted. Pinning the node does not
pin the card: the paper's card was GPU-92c546f2-0257-98c9-1257-c45d68382d26, so a pinned job should print its UUID.

## GPU gate

The run is a measurement at batch size 1 by design, so the throughput items of the checklist do not apply. The card
was sampled every second (800 samples, `l40s_iteration_energy/power.csv`): 99% use and 186.7 to 198.1 W of 350 W
during the repeats, 2,520 MHz throughout. The job held the card for 13 min 30 s, 6 min of it for the spec script's
ONNX Runtime check on the CPU.

## Files

- `l40s_iteration_energy.sbatch`: the job. `sudoku_mlp_spec.py`: writes the spec from the paper's graph and the paper's
  start states and puzzles (`EdgeTRM/edge/assets/sudoku_mlp/init.npz`, `puzzles_0_100.npz`); fp32 on ONNX Runtime
  solved 3 of the first 5 puzzles, so the start and the graph belong together.
- `l40s_iteration_energy/power.csv`: power, use, temperature and SM clock each second.
- `l40s_iteration_energy/step_b1_fp16.engine.json`: the engine record.
- The engine and the spec stay on Babel in `~/firstlight_runs/l40s_energy_11363828/`.
- Commit 57ef563 of branch `energy` ran job 11363828; commit 9a60485 ran job 11364254
  (`l40s_iteration_energy_heat.sbatch`, its samples in `l40s_iteration_energy_heat/power.csv`).

## Evidence

From `~/fl_energy_l40s_11363828.out` on Babel (node babel-m5-16):

```
trt 10.13.3.9 ort 1.22.0 numpy 2.4.2
gpu NVIDIA L40S nvml GPU-f7606bb9-bb9d-dedf-2853-9526a00e7b77 205381259982 mJ
NVIDIA L40S, GPU-f7606bb9-bb9d-dedf-2853-9526a00e7b77, 610.43.02, 350.00 W, 2520 MHz
commit 57ef5638380dd5136cd3d66ca8928b54cb588dc9
spec /home/skolawol/firstlight_runs/l40s_energy_11363828/spec/spec.json: 100 puzzles; fp32 on ONNX Runtime solves 3 of 5
engine step_b1_fp16.engine  tensorrt 10.13.3.9 on NVIDIA L40S
repeat 1: 303.62 mJ per iteration  1.593 ms per iteration  190.6 W  (37500 iterations)
repeat 2: 312.67 mJ per iteration  1.592 ms per iteration  196.4 W  (37500 iterations)
repeat 3: 314.28 mJ per iteration  1.592 ms per iteration  197.4 W  (37500 iterations)
energy 312.67 mJ per iteration, median of 3 repeats (spread 303.62 to 314.28); 1.592 ms, 196.4 W
engine /data/user_data/skolawol/e1/work/sudoku_mlp/dyn_H3_b1_fp16.engine  tensorrt 10.13.3.9 on NVIDIA L40S
repeat 1: 312.88 mJ per iteration  1.586 ms per iteration  197.3 W  (37500 iterations)
repeat 2: 313.73 mJ per iteration  1.586 ms per iteration  197.9 W  (37500 iterations)
repeat 3: 313.46 mJ per iteration  1.586 ms per iteration  197.6 W  (37500 iterations)
energy 313.46 mJ per iteration, median of 3 repeats (spread 312.88 to 313.73); 1.586 ms, 197.6 W
```

From `~/fl_energy_heat_11364254.out` (node babel-q9-28):

```
gpu NVIDIA L40S nvml GPU-84217731-1359-8485-a606-01003b6d439d 1247289066399 mJ
before heat: 31.66 W, 29, 315 MHz
energy 702.15 mJ per iteration, median of 3 repeats (spread 677.31 to 707.35); 2.600 ms, 270.0 W
after heat: 159.33 W, 54, 2520 MHz
energy 306.94 mJ per iteration, median of 3 repeats (spread 306.67 to 309.96); 1.574 ms, 195.0 W
engine /data/user_data/skolawol/e1/work/sudoku_mlp/dyn_H3_b1_fp16.engine  tensorrt 10.13.3.9 on NVIDIA L40S
energy 298.82 mJ per iteration, median of 3 repeats (spread 298.67 to 299.19); 1.578 ms, 189.3 W
```

The paper's windows, from `EdgeTRM/results/energy/babel_l40s/sudoku_mlp/energy.json` (`trt_fp16_b1_fixed`; mJ per
step, mean W, °C at start and end) and its log `logs/e1_en_sudoku_mlp_10567771.out`:

```
382.2 237.4 77 74
364.6 226.9 71 71
357.3 222.4 70 69
352.8 220.0 65 67
350.9 218.9 67 67
idle W: 88.8 87.6 86.0 84.9 84.5 (start), 113.9 101.3 (end)
19:14:03 sudoku_mlp trt_fp16_b1_fixed w2 222.4 W 357.26 mJ/step 1.606 ms/step 8.031 J/solved acc 0.712 2520.0 MHz clean
```
