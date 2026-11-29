# Does the check carry to models with no loop?

**Question.** The paper's check compares a build's hidden state after two iterations with the host's fp32 run. Applied
to an ordinary transformer, with the final hidden state in place of the second iteration, does the phone threshold
still separate broken builds from correct ones? The answer sets who FirstLight is for: everyone who quantizes a
transformer for a phone, or people with looped models.

**Why the final hidden state.** In a looped model a faulty operation runs at every iteration, so iteration 2 shows it.
In a feed-forward model a fault in a late layer is invisible at an early one. The equivalent point is the last hidden
state before the output head. Three more taps, evenly spaced over the depth, are kept to see where a fault enters.

## Design (proposed; Steven approves the models, devices and label rule, and it is then fixed before any run)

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
