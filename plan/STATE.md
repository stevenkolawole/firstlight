# State (resume here)

Updated 2026-11-28. Phase: building. `firstlight.check` exists; 6 of 13 targets pass as tests (`.venv/bin/python -m pytest`).

## What FirstLight is
A toolkit that says whether a compiled model computes the right thing on a device and what an answer costs there,
plus a benchmark of real silent faults that scores any detector. It releases the tooling promised in the paper
"Intelligence per Iteration" (`~/workspace/emnlp-26/EdgeTTC_MLSys`, final at commit 5013ee1). The research scripts
it draws on are in `~/workspace/emnlp-26/EdgeTRM` (named by experiment; port, do not import).

## Decisions Steven has made (2026-11-28)
- Name and repo: `firstlight`, private until he says otherwise. Not a minimal artifact; reviewers are not the audience.
- Engineering model: Tianqi Chen's and CMU Catalyst's projects (TVM, XGBoost, MLC-LLM, XGrammar, FlashInfer).
- Scope: the iteration contract for any model, the pure check with a laptop quickstart and CI gate, the benchmark as
  a detector-scoring suite, thin device backends, repair, pricing with energy. Overlap with existing tools is fine,
  and so is integrating with them (MLPerf and others).
- Energy stays in the first release: an AGX Xavier (the paper's board) is expected within days. Board specifics live
  in a description file; the reader code is board-agnostic.
- Site: the docs site, linking the arXiv preprint and Tilted Bowl ("builds on"). Unpublished until he says.
- Benchmark on Hugging Face; raw states go to the private Hugging Face dataset `firstlight-raw` first.
- The non-looped experiment pins QAIRT 2.51 (AI Hub's default; 2.45 is no longer offered).
- Text: STE where the reader acts or looks up, the writing guide elsewhere (`docs/style-map.md`). The STE skill is
  installed at `~/.claude/skills/simplified-technical-english/`.
- Scope stays with looped models (decided 2026-11-29, after the non-looped result). Ordinary transformers are
  not a first-release target.
- The iteration contract's shape (one ONNX graph of one iteration; state names in and `<name>_out` out; `logits`;
  optional `q_halt`; a start state or start graph; `spec.json`) is signed off (2026-11-29).
- Babel's Hugging Face token is in `~/.config/firstlight/hf_token` (mode 600), read through `HF_TOKEN_PATH`;
  `~/.cache/huggingface` there links to the shared `/data/hf_cache`, so no token goes there.
- Held until outside demand: fault diagnosis, the toolchain-version tracker, TFLite Micro.

## Measured so far
- Four targets replay from local records (script inline in the session, to be the first test): both thresholds,
  held-out phones 47 of 47 broken caught and 0 of 24 correct flagged, A100 16 of 16 and 0 of 28.
- p4d holds about 5 GB of graphs and host references, no device states; all can be rebuilt.
- Babel `$HOME/aihub_faults`: 274 MB of records for 107 phone chains, 84 packed. The packed states (every one of 8
  iterations, 100 inputs) are under `/data/user_data/skolawol/aihub_faults/`. `$HOME` has 7.3 GB free.
- Babel `/data/user_data/skolawol` (job 11317935, `~/inventory_faults.out`): phone chains 24.9 GB in 84 files (Maze 16 GB,
  Sudoku-attn 3.0, Sudoku-MLP 3.0, HRM 2.9; a Maze chain is 1.2 GB); `trt_faults` 22 GB in 95 files; `trt_gate` 9.9 GB
  in 4 files. Extracting iterations 1 and 2 of 8 in fp16 would cut the phone chains to about an eighth (estimated).
- No Python environment with the AI Hub client was found on the laptop, Babel (`~/venvs` is gone) or p4d. The laptop
  and Babel hold AI Hub configuration; p4d holds none. The experiment's environment is built fresh on the laptop:
  exports of the three small models and a 50-input host run are light work.
- IPW's monitor has no Jetson collector and needs Python 3.13, Rust and protoc; not used as the base.

## Running
Nothing on the clusters.

## Raw states (measured)
- Uploaded to the private Hugging Face dataset `firstlight-raw` (199 files: the 195 extracted, `manifest.json`,
  `README.md`, `.gitattributes`). The first upload job ran out of memory at 8 GB; the second used 32 GB and two workers.
- 15 GB under `/data/user_data/skolawol/firstlight_raw/`, manifest copied to `~/firstlight_raw_manifest.json`.
- Replay (`scripts/replay_check.py`): all 72 held-out phone builds and all 50 builds on each GPU recompute to within
  1e-5 of the recorded iteration-2 cosine; the GPU threshold recomputes to 0.8557187; no verdict changes.
- The 12 TRM and HRM builds of the older TensorRT script kept the L40S's states only (matched to 1e-7); the A100's
  were overwritten (A100 records match these files only to 5e-3). The dataset README says so.

## Built
- `firstlight/check.py`: `cosine`, `check` (a `Verdict` with its margin), `calibrate` (lowest cosine of a correct
  build). Tests replay six targets from records copied into `tests/data/` (phone_threshold, gpu_threshold,
  heldout_phones, a100_transfer, output_agreement_baseline, one_iteration_auroc). Reviewed: rejected once with seven
  fixes, accepted after them; the review's causes are rules in `plan/STANDARDS.md`.
- `scripts/extract_states.py`: tested on synthetic files only.

## Non-looped experiment: done (results in `plan/experiments/non_looped_check.md`)
- Outcome 1 by the fixed rule, with four limits: two broken graphs, all faults in the quantized graph (host
  simulation reproduces them), a label rule that misses a chance-level binary classifier, a shrinking margin with depth.
- Environment: `.venv` on the laptop (torch 2.14.1 CPU, transformers 5.20.2, timm 1.0.31, qai-hub 0.59.0).
- `plan/experiments/non_looped_check.py <model>` exports a model with four hidden-state taps, fixes 50 evaluation and
  50 calibration inputs, and writes the fp32 host reference under `plan/experiments/non_looped_check_work/` (not in git).
- Host references written (measured): SmolLM2-135M next-token accuracy 0.399 on 50 windows of 128 tokens, taps after
  blocks 7, 15, 22, 30; MiniLM-L6 SST-2 accuracy 0.96 on 50 sentences, taps after blocks 1, 3, 4, 6.
- DeiT-Tiny host reference written (measured): top-1 accuracy 0.82 on the first 50 images of `ILSVRC/imagenet-1k`
  validation (50 classes), taps after blocks 3, 6, 9, 12. Steven accepted that dataset's terms on 2026-11-29.
- First device records (measured): the fp16 MiniLM build on the Galaxy S23, S24 and S25 has cosine 1.0000 with the host
  at every tap and accuracy 0.96. The fp16 builds of both text models fail on the Galaxy S21 with the visible error
  `Failed to call QnnSystemDlc_composeGraphs`; kept as recorded failures, cause not examined.
- The laptop has the AI Hub profiles `acct2` and `acct3` but not the main one (Babel has all three).
- AI Hub no longer offers QAIRT 2.45, the version behind the paper's phone builds (it lists 2.50, 2.51 as default and
  2.52). The experiment pins 2.51. The paper's phone threshold was set under 2.45, so "unchanged threshold" here also
  crosses a toolchain version.
- Each graph outputs its top-1 prediction, not its logits: the language model's logits are 1.2 GB per job.

## Next
1. Write the extraction job for iterations 1 and 2 (gap `state_inventory`); it needs the name of the private
   Hugging Face dataset and a login there.
2. `plan/STANDARDS.md` is written (citations spot-checked against the fetched files); Steven reviews it.
3. Run `plan/experiments/non_looped_check.md` (design approved).
4. Steven reviews `plan/LOOP.md`, `plan/targets.yaml`, `plan/gaps.yaml`, `docs/glossary.md`, `docs/style-map.md`,
   then types `/loop`.

## Sign-off order (agreed 2026-11-29)
At each of three milestones (laptop quickstart, first device backend, release): the first-time user
(`plan/reviewers/first_user.md`), then the review modeled on Hazy Research practice (`re_hazy_modeled.md`), then the
review modeled on Omar Khattab's essay (`khattab_modeled.md`), then Steven. The two persona reviews run on Fable. Steven is the only human tester, after the three agents. Each brief cites only quotes matched in
the source text. They are simulations; none speaks for the person.

## Waiting on Steven
- **Maze's unit of an iteration (measured 2026-11-29, paper not touched).** `EdgeTRM/h1_exports_unused/maze/
  stepc_H1_op13.onnx` has a third of the operations of `edge/assets/maze/stepc_H3_op13.onnx` (10 against 30 softmax,
  61 against 181 MatMul), yet one call of each gives identical outputs (every cell, halting output difference 0.0), and
  three calls of the first differ from one call of the second. For Sudoku-MLP the two graphs behave as their names say
  (three one-cycle calls equal one three-cycle call, difference 0.0). Every Maze host reference behind the paper
  (phones, TensorRT, `trt_gate`) matches the three-cycle graph call by call. Not yet known: which export is wrong, and
  whether the paper counts a Maze call as 3 iterations (which would make Maze's per-iteration time and its
  iteration-2 check point off by 3). Steven (2026-11-29): fix it without asking; an agent is reading the code.
- The calibration set for the quantize jobs: 50 inputs that follow the 50 evaluation inputs in each validation set
  (proposed; the approved spec does not name one).
- Review of the files in item 4.
- The AI Hub daily limit (default written in LOOP.md: 40 compile and 40 inference jobs).
- The tolerances in `plan/targets.yaml` (proposed; the file is frozen once he accepts it).
- `plan/STANDARDS.md` replacing ENGINEERING.md section 3 for this repo, the Python floor (3.10) and Sphinx.
- Creating the private GitHub repo `stevenkolawole/firstlight` (nothing is pushed; the repo is local only).

## Related tools (agent report, 2026-11-28; from page summaries, defaults not confirmed in source)
- Polygraphy (NVIDIA, Apache-2.0): compares TensorRT with ONNX Runtime outputs, per layer, on one machine; has a
  cosine compare function with a fixed default and a `BaseCompareFunc` / `BaseRunner` extension point. No deployed
  device against an fp32 host, no threshold per toolchain, no repair.
- ExecuTorch developer tools: compare intermediate outputs captured on a device with the exported graph's, by MSE,
  L1 or SNR; report a number, no pass or fail; ExecuTorch builds only.
- AI Hub: the docs show a manual device-against-PyTorch output comparison; no gate. AIMET, ONNX Runtime's and
  TFLite's debuggers compare on the host.
- MLPerf: Loadgen takes a system under test through `IssueQuery`; Power uses PTDaemon; Tiny uses the EEMBC runner.
  No documented route for adding a compliance test.
- Found nowhere: a check across toolchains with a carried threshold, repair, energy per iteration, a benchmark of
  silent-wrong builds.
- Wording to avoid: "no tool compares device tensors with a reference" (false for ExecuTorch); "cosine checking is
  new" (Polygraphy has it).
- Integration candidates, cheapest first: a Polygraphy compare function and runner; the AI Hub inference-job
  adapter (needed anyway); an ExecuTorch comparator; a Loadgen system under test; a PTDaemon log reader.
