# Benchmark and hidden states

FirstLight ships labels and detector scores for 280 builds from
[Intelligence per Iteration](https://arxiv.org/abs/2611.39471), including 94 broken builds.
Use them to test a detector of broken builds without a device: each build has its label and the
signals a detector could read after 1 or 2 iterations.

## Score a detector

```bash
firstlight bench firstlight.bench:hidden_state_2
```

```text
set     threshold  broken missed  correct flagged
phones  0.8207     0 of 47        0 of 24
a100    0.8557     0 of 16        0 of 28
```

Use `firstlight bench my_detector.py:score` to score your own function. It takes a build's
`signals` dictionary and returns a number. Higher scores mean a build is more likely correct.
Raise `KeyError` for a missing signal to skip that set. The threshold is the lowest score of a
correct build in the calibration set.

| Held-out builds | Calibration builds | Held-out labels (correct / degraded / broken) |
|---|---|---|
| 72 Snapdragon phone builds | 80 other phone builds | 24 / 1 / 47 |
| 50 A100 builds | 50 L40S builds | 28 / 6 / 16 |

The 28 builds outside these sets count toward the census.

## Record format

`firstlight/data/build_census.json` contains one entry per build in `rows`.

| Field | Meaning |
|---|---|
| `set` | `phones_threshold`, `phones_held_out`, `gpus_threshold`, `gpus_held_out`, or `census_only`. |
| `device`, `toolchain`, `model`, `precision` | Build identifiers. |
| `accuracy_ratio` | Final build accuracy divided by the reference accuracy. |
| `label` | `correct` at a ratio of 0.95 or higher, `broken` below 0.5, and `degraded` in between. |
| `reference` | `host fp32`, `board fp32`, or `best board fp32`. |
| `signals` | Available values from `cosine_1`, `cosine_2`, `output_agreement_1`, `output_agreement_2`, and `projected_distance_8` (DiFR). |
| `source` | GitHub issue number for a contributed row, for example `"issue 12"`. |

## Hidden states

[Download the data on Hugging Face](https://huggingface.co/datasets/stevenkolawole/firstlight-raw).
The files contain fp16 hidden states for the phone and GPU builds after iterations 1 and 2.
The [manifest](https://huggingface.co/datasets/stevenkolawole/firstlight-raw/blob/main/manifest.json)
lists each file's shapes and checksum.

| Folder | Contents |
|---|---|
| `aihub_faults/` | Phone states in `zH_steps` and `zL_steps`, with iterations on axis 0. |
| `trt_faults/work/` | L40S and A100 states. `keep` lists the iterations. |
| `trt_gate/work/` | L40S states for 12 builds whose A100 states are missing. |
| `chains/aihub_faults/` | The full phone runs that `aihub_faults/` was cut from: every iteration, in full precision (84 files, 26 GB). |

The benchmark records and hidden states are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
