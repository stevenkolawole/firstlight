# Does the check carry to models with no loop?

**Question.** The paper's check compares a build's hidden state after two iterations with the host's fp32 run. Applied
to an ordinary transformer, with the final hidden state in place of the second iteration, does the phone threshold
still separate broken builds from correct ones? The answer sets who FirstLight is for: everyone who quantizes a
transformer for a phone, or people with looped models.

**Why the final hidden state.** In a looped model a faulty operation runs at every iteration, so iteration 2 shows it.
In a feed-forward model a fault in a late layer is invisible at an early one. The equivalent point is the last hidden
state before the output head. Three more taps, evenly spaced over the depth, are kept to see where a fault enters.

## Design (approved by Steven on 2026-11-28; fixed)

| | |
|---|---|
| Models | A vision transformer (DeiT-Tiny), a language model with rotary position embeddings (SmolLM2-135M, 128 tokens), an encoder (MiniLM-L6 with a classification head). A model whose export or compile fails is replaced once, and the replacement is recorded. |
| Precisions | fp16 (expected correct), w8a8 (the standard setting), w8a16 |
| Devices | Galaxy S21, S23, S24, S25 (the Snapdragon generations of the paper's held-out set) |
| Toolchain | QNN through Qualcomm AI Hub, the QAIRT version pinned and recorded |
| Inputs | 50 per model, fixed and recorded; the first 50 of each task's validation set |
| Builds | 3 models x 3 precisions x 4 devices = 36 |
| Reference | fp32 host run with ONNX Runtime on the same inputs |

**Labels.** As in the paper: a build is correct at 95% or more of the host's task accuracy, broken below 50%, degraded
between. Task accuracy is top-1 on labelled inputs (ImageNet class, next token of held-out text, class label), so the
label does not depend on the hidden state.

**The check.** Cosine between the build's final hidden state and the host's, averaged over inputs, against the phone
threshold 0.8207 unchanged. Baseline: agreement of the outputs with the host's, at the threshold carried over the same
way as in the paper's check table.

**What is counted.** Broken builds missed and correct builds flagged, for the check and for the baseline; the AUROC of
each; and the lowest cosine of a correct build per model (the threshold this set would itself give).

## Outcomes, decided in advance

1. **The threshold carries** (no broken build missed, no correct build flagged, at least 5 broken builds in the set):
   the tool's first release covers ordinary transformers.
2. **Faults appear but the threshold does not carry** (a miss or a false alarm, AUROC still 1.0): the tool covers them
   with a calibration step per model family; the release says so.
3. **Fewer than 5 broken builds:** the set cannot test the check. Reported as such; the scope stays at looped models
   unless Steven widens the set.

## Limits

- AI Hub: at most 40 compile and 40 inference jobs a day, one account. Tokens and `~/.qai_hub` are never printed.
- Exports run where the earlier AI Hub work ran (Babel login node, niced); nothing heavy on the laptop.
- No number is quoted before every one of the 36 builds has a written record or a recorded failure.

## Not verified yet

Whether each model exports with static shapes and compiles at each precision; ImageNet access on the machine that
runs the host reference; how long the AI Hub queue takes.

## Results (2026-11-29; measured; records in `non_looped_check_work/`, scores from `non_looped_check.py score`)

All 36 builds ran to a record or a recorded failure. QAIRT 2.51, profile `acct2`. Host simulation: `non_looped_check.py simulate <model>`.

| | Count |
|---|---|
| Records | 29 |
| Visible failures (Galaxy S21, `Failed to call QnnSystemDlc_composeGraphs`) | 7 |
| Correct | 16 |
| Degraded | 7 |
| Broken | 6 |
| Broken missed by the check (threshold 0.8207, final hidden state) | 0 |
| Correct flagged by the check | 0 |
| AUROC, check / output agreement | 1.0 / 1.0 |
| Broken missed by output agreement at the carried threshold (4.4e-5) | 6 |

By the outcomes fixed in advance this is outcome 1: no miss, no false alarm, at least 5 broken builds. Four facts
limit what it shows.

1. **The six broken builds are two graphs.** All six are SmolLM2's w8a8 and w8a16 builds on the S23, S24 and S25.
   Each graph gives the same output on every phone (final cosine 0.004 and 0.41; accuracy 0.000-0.010 against 0.399).
2. **Every fault is in the quantized graph, not the device.** Run on the host with ONNX Runtime, the quantized graphs
   that AI Hub produced reproduce each device result: SmolLM2 w8a8 accuracy 0.002 (cosine 0.0005), w8a16 0.002 (0.31);
   MiniLM w8a8 and w8a16 0.48 (0.24); DeiT w8a8 0.80 (0.91), w8a16 0.82 (0.9985). A host simulation would catch every
   fault here. In the paper's held-out phone set, by contrast, 36 of 47 broken builds were correct in simulation.
3. **The label rule mislabels a failed binary classifier.** MiniLM's quantized builds score 0.48 on SST-2, chance
   for two classes and exactly 50% of the host's 0.96, so they label degraded, not broken. Their final cosine is 0.21
   to 0.24, and the check fails all eight. Counted as broken, the check would catch 14 of 14.
4. **The margin on correct builds shrinks with depth.** The lowest correct cosine is DeiT w8a8 at 0.909, against 0.98
   after block 3 of 12. A deeper model may push a correct build below 0.8207 (inferred, not tested).

The carried output-agreement threshold comes from Sudoku cells and is near zero, so its six misses say little;
with its own threshold, agreement separates these builds as well as the check does (AUROC 1.0).
