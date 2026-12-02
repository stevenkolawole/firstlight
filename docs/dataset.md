# The FirstLight benchmark

This card describes the benchmark records that ship with FirstLight and how to score a detector on them.

## In short

- The benchmark holds the label and the label-free signals of each of the 280 builds of the paper "Intelligence per
  Iteration": 94 of them run without an error and are broken (replayed by `tests/test_bench.py`).
- `firstlight bench module:function` scores any detector on the held-out phones and on the A100, with no change to
  the package. The paper's check, output agreement and DiFR are built-in detectors, and each reproduces its cells
  of the paper's check table.
- The records hold scores, not hidden states. The hidden states stay in a private dataset; a group can ask for them
  or add a device as described below.
- The A100 set has gaps: 12 of its builds have no hidden states, it does not record output agreement after
  iteration 1 or the DiFR distance, and one of its builds has no label.
- The records are licensed under CC BY 4.0, in the package and in any separate release; the code is under the
  Apache License 2.0.

## What a detector sees

A detector is a Python function of one build's signals, a `dict` of floats. It gives a score: a higher score means
the build is more likely correct. `firstlight bench` sets the threshold at the lowest score of a correct build in
the threshold builds of a set, and counts the broken held-out builds at or above it (missed) and the correct
held-out builds below it (flagged). This is the rule of the paper's check table.

```
firstlight bench firstlight.bench:hidden_state_2
```

It prints:

```
set     threshold  broken missed  correct flagged
phones  0.8207     0 of 47        0 of 24
a100    0.8557     0 of 16        0 of 28
```

To score your own detector, give its file and function, for example `firstlight bench my_detector.py:score`.

A detector that reads a signal that a set does not record raises `KeyError`, and that set prints `-`. A detector
sees no label, accuracy or device name, so it cannot read the answer from the record.

| Built-in detector | Signal | Phones: broken missed (correct flagged) | A100: broken missed (correct flagged) | Paper's check table |
|---|---|---|---|---|
| `hidden_state_2` | cosine after iteration 2 (the check) | 0 of 47 (0 of 24) | 0 of 16 (0 of 28) | 0, 0 |
| `hidden_state_1` | cosine after iteration 1 | not recorded | 2 of 16 (0 of 28) | not recorded, 2 |
| `output_agreement_2` | output agreement after iteration 2 | 5 of 47 (0 of 24) | 8 of 16 (0 of 28) | 5, 8 |
| `output_agreement_1` | output agreement after iteration 1 | 26 of 47 (4 of 24) | not recorded | 26 (4), not recorded |
| `projected_distance_8` | DiFR distance after iteration 8, negated | 0 of 47 (0 of 24) | not recorded | 0, not recorded |

## Sets

| Set (`set` field) | Builds | Correct, degraded, broken | Role | Signals recorded |
|---|---|---|---|---|
| `phones_threshold` | 80 Snapdragon NPU builds (QNN) | 65, 3, 12 | sets the phone threshold | all five |
| `phones_held_out` | 72 Snapdragon NPU builds (QNN) | 24, 1, 47 | scored with the phone threshold | all but `cosine_1` |
| `gpus_threshold` | 50 L40S builds (TensorRT) | 29, 5, 16 | sets the GPU threshold | `cosine_1`, `cosine_2`, `output_agreement_2` |
| `gpus_held_out` | 50 A100 builds (TensorRT) | 28, 6, 16 | scored with the GPU threshold | `cosine_1`, `cosine_2`, `output_agreement_2` |
| `census_only` | 28 builds on the Jetson AGX Xavier and Nano (TensorRT), the Raspberry Pi 4 and a server CPU (ONNX Runtime) | 23, 2, 3 | counted in the census, not scored | none |

The census_only builds have no hidden state after iteration 2 in their records, so `firstlight bench` does not
score them.

## Schema of `firstlight/data/build_census.json`

<!-- ste: descriptive -->
The file is one JSON object. `rows` is a list with one object for each build. Each object has these fields:

- `set`: the set of the build (see the table above).
- `device`: the name of the device, for example `Samsung Galaxy S21` or `A100`.
- `toolchain`: `QNN`, `TensorRT` or `ONNX Runtime`.
- `model`: the looped model, for example `maze` or `hrm_sudoku`.
- `precision`: the precision of the build as the research records write it, for example `w8a8` or `int8mm`.
- `label`: `correct`, `degraded` or `broken`.
- `accuracy_ratio`: the accuracy of the build at its last iteration, divided by the accuracy of its reference.
  The label comes from this value: `correct` at 0.95 or more, `broken` below 0.5.
- `reference`: the run that gives the reference accuracy. `host fp32` is the host run. `board fp32` is the fp32
  build on the same board. `best board fp32` is the highest accuracy of an fp32 board build of the same model.
- `signals`: the signals that a detector can read. A signal that is not recorded for the build is not in the dict.

The signals are:

- `cosine_1`, `cosine_2`: the cosine after iteration 1 and after iteration 2.
- `output_agreement_1`, `output_agreement_2`: the output agreement after iteration 1 and after iteration 2.
- `projected_distance_8`: the DiFR distance after iteration 8 (Karvonen et al., 2025). It is the mean norm of the
  difference between the hidden state and the reference after a random projection to 8 dimensions, divided by the
  mean norm of the projected reference. A higher value is farther from the reference.
<!-- ste: end -->

`scripts/build_census.py` writes the file from the research records, with the rules of the paper's census script.
It writes no hidden state, no path on a research machine and no account name.

## Licence

The records in `firstlight/data/` are licensed under the Creative Commons Attribution 4.0 International License
(CC BY 4.0, [LICENSE-data](../LICENSE-data)), in the package and in any separate release of the benchmark. The code
is under the Apache License 2.0 ([LICENSE](../LICENSE)). The README gives the licences of the two example models.

## Hidden states, and how to get or add them

The hidden states after iterations 1 and 2 of the phone and GPU builds are in the private Hugging Face dataset
`firstlight-raw`, in fp16, and are not released. A group that needs them for a detector that reads hidden states
can ask for them by opening an issue on the
[FirstLight repository](https://github.com/stevenkolawole/firstlight/issues), so the request and its answer stay public.

The way to add a device below is proposed, not decided. A group runs the paper's models on the device with `firstlight device` or its own toolchain,
does the check against the host run, measures the accuracy of each build at its last iteration, and sends one row
for each build in the schema above, with the hidden states after iterations 1 and 2 if it can share them. The way
to send such rows is not yet decided either.

## The A100 gap

| What is missing | Builds | Effect |
|---|---|---|
| Hidden states | 12 A100 builds of the older TensorRT script: HRM, Maze, Sudoku-attn and Sudoku-MLP at fp16, int8mm and int8proj | The script wrote the states of both GPUs to the same path, and the L40S run overwrote the A100's. Recomputed from the surviving files, their cosines match the records only to 5e-3; the records' cosines date from the run itself (inferred: the overwrite came later). A detector that reads hidden states cannot be scored on these 12 builds. |
| Output agreement after iteration 1 | all 50 A100 builds (and the 50 L40S builds) | Not recorded; `output_agreement_1` prints `-` for the A100. |
| DiFR distance | all 50 A100 builds (and the 50 L40S builds) | Not recorded; `projected_distance_8` prints `-` for the A100. |
| A label | 1 DeepThinking forced-INT8 build on each GPU (2 in all) | No accuracy is recorded, so the two builds are outside the 280 and outside the sets. |

Each gap closes only with a new run on an A100; the records hold nothing more to recover them from.

## Evidence

- Census of 280 builds and 94 broken: replayed. `tests/test_bench.py::test_the_census_has_the_builds_and_the_broken_builds_of_the_paper`
  checks the totals against `plan/targets.yaml` (`build_census`) and the count for each device and toolchain against
  Table tab:faults of the paper (`EdgeTTC_MLSys/scripts/fault_census.py`: phones 152 with 59 broken and 4 degraded;
  GPUs 100 with 32 and 11; Jetson AGX Xavier 14 with 1 and 2; Jetson Nano 6 with none; Raspberry Pi 4 and server CPU
  4 each with 1 broken). The build list of `scripts/build_census.py` equals the paper's `builds()` as a multiset of
  device family, precision, model and label (checked once on 2026-12-02).
- Check-table cells: replayed. `tests/test_bench.py::test_bench_reproduces_each_cell_of_the_check_table` asserts
  each cell of `EdgeTTC_MLSys/tables/check.tex` (commit 5013ee1).
- Signals equal the records (replayed) that `firstlight replay` reads (`phone_held_out.json`, `gpu_builds.json`,
  `phone_first_set.json`): `tests/test_bench.py::test_the_census_signals_equal_the_records_that_replay_reads`.
- Each label follows from `accuracy_ratio` by the rule (replayed):
  `tests/test_bench.py::test_each_label_follows_from_the_accuracy_ratio`.
- The A100 hidden-state gap (not tested here; stated by the dataset's own README): the README of `firstlight-raw`, in `scripts/upload_raw.py` ("The A100's states for
  these 12 builds do not exist"; cosines recompute to 5e-3). The 12 builds are the `trt_gate` rows of
  `firstlight/data/gpu_builds.json` with `gpu` `a100`.
- The unlabelled DeepThinking builds (replayed from the record): the two rows of `firstlight/data/gpu_builds.json` with build `int8strict`, model
  `dt_maze33`, and no `verdict`.
- DiFR: cited in the paper as `karvonen2025difr`; its check table calls it "Projected distance, iteration 8". The
  definition of `difr_k8_rel_s8` is in `EdgeTRM/build_check_baselines.py`, lines 125 to 134 (seed 0).
