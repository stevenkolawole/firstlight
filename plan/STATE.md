# State (resume here)

## In short

- This is the resume file for the FirstLight build: read it first in a new session.
- Phase is building; 7 of 13 frozen targets pass, and `plan/progress.py` prints the bar.
- The laptop quickstart is signed off by the three review agents and by Steven (2026-11-30). Steven: the user path
  must get simpler; that is the next proposed gap, with the first device backend (Qualcomm AI Hub).
- The paper's phone output-agreement baseline was corrected (5 of 47, not 39) on 2026-11-29.
- Decisions still waiting on Steven are listed under "Waiting on Steven".

Updated 2026-11-30.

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
The final quickstart review round (see In short).

## Resume here (quickstart milestone, final review round)
- Sign-offs: first-time user run 5 would keep using it but found a BLOCKING blind spot (below); Khattab persona
  (deepened, Fable) SIGNED OFF round 3; Ré persona (deepened, Fable) round 3 stopped by the usage limit: resume that
  agent with SendMessage, or rerun from plan/reviewers/re_hazy_modeled.md.
- Blind spot: a build that breaks only the output head (after check_state) passes with cosine 1.0000 while it solves
  11 of 200 (reference 193); with --answers the accuracy prints but the verdict stays pass, exit 0. Also: with a zero
  start state, a broken recurrent weight cannot show at iteration 1.
- Next, no decision needed: README states that the check sees only faults that reach check_state; scope "every broken
  build left the path" to the paper's 280 builds; the iteration-1 caveat; an ONNX export recipe; the answers shape;
  remove the two private research paths; give the check's cost as a ratio; silence the numpy warning on non-finite
  states.
- Steven approved (2026-11-30): (1) with --answers, a build whose accuracy is broken by the label rule fails
  (exit 1); (2) output agreement after iteration 2 becomes a second signal, reported beside the cosine, with its own
  threshold set by calibrate. Open: yt-dlp permission for Ré talk transcripts (optional).
- Persona sources: ~/workspace/persona-sources/{re,khattab}/ (dossiers verified: 110 and 141 quotes verbatim).

## Built
- `firstlight bench` (branch `bench`): scores a detector given as `module:function` or `file.py:function` on
  `firstlight/data/build_census.json` (280 builds, labels and signals only, written by `scripts/build_census.py`).
  The five built-in detectors reproduce all 10 cells of the paper's check table; the card is `docs/dataset.md`.
  Waiting on Steven: the interface, the licence of a Hugging Face release, and the address for state requests.
- `firstlight/check.py`: `cosine`, `check` (a `Verdict` with its margin), `calibrate` (lowest cosine of a correct
  build). Tests replay six targets from records copied into `tests/data/` (phone_threshold, gpu_threshold,
  heldout_phones, a100_transfer, output_agreement_baseline, one_iteration_auroc). Reviewed: rejected once with seven
  fixes, accepted after them; the review's causes are rules in `plan/STANDARDS.md`.
- `scripts/extract_states.py`: tested on synthetic files only.

## Laptop quickstart (on main)
- `firstlight check SPEC BUILD -i INPUTS.npz -t THRESHOLD` (`firstlight/__main__.py`) runs the host run and the build
  under ONNX Runtime CPU for 2 iterations on the same inputs and prints the verdict, cosine, threshold and margin;
  exit 0 on pass, 1 on fail. The threshold has no default. Tests: `tests/test_cli.py`.
- Example `examples/deepthinking_maze/` (4.7 MB, not in git, `.gitignore`): fp32 step `dt_maze33_step.onnx` (the
  graph the INT8 graphs were quantized from; same outputs as `dt_step_fold.onnx`, max difference 0.0), the start
  graph with `h0` renamed `thought`, builds `w8a8_sym.onnx` (Babel `qdq_sym.onnx`) and `w8a8_ort.onnx`
  (`qdq_ortq_asym.onnx`, ONNX Runtime's quantizer), 10 mazes. Sources and md5s in `SOURCES.txt`; script and JSON
  in `measurements/`.
- Measured (ONNX Runtime 1.23.2 CPU, default and disabled graph optimization agree to 1e-6): cosine after iteration
  2, 100 mazes: fp32 1.0000, ORT quantizer 0.9984, symmetric rewrite 0.0552; 10 mazes: 1.0000, 0.9984, 0.0558.
  Accuracy at 300 iterations, 10 mazes: 1.0, 1.0, 0.0. `qdq_fold.onnx` gives the same numbers as the ORT quantizer
  graph. The fp32 states match the Babel host reference to 2.4e-7.
- Only the symmetric rewrite (`e1_qdq.fold_and_sym`, the graph TensorRT builds) is the silent fault under ONNX Runtime.
- Clean venv (Python 3.10.16): clone, `pip install`, verdict in 19.8 s, with the example copied from disk.
- `host_run` predicts by `argmax(-1)` with no mask; DeepThinking logits have the class on axis 1, so its
  `Reference.accuracy` is wrong for DeepThinking. The check uses only the states.

## CI gate (branch `ci-gate`, not pushed)
- `firstlight check` gives exit code 2 and `error: <type>: <cause>` on stderr for any error (ONNX Runtime load errors
  are not subclasses of RuntimeError). `action.yml` (composite; output `exit-code`), `.github/workflows/test.yml`
  (ruff on `firstlight tests`, default pytest, Python 3.10), `.github/workflows/check-example.yml` (broken build exit
  1, fp32 build exit 0). A clean clone with an empty HOME: 50 passed, 5 skipped (paper graphs absent).
- `ruff` over the whole repo fails on `plan/experiments/non_looped_check.py` and the example scripts; CI checks only
  `firstlight tests`, as the local gate does.

## AI Hub backend (on main since 4ed0f5a; integer inputs since e270bdb)
- `firstlight device SPEC BUILD --device NAME -i INPUTS -o STATES.npz [--toolchain qnn|tflite]`
  (`firstlight/aihub.py`): one compile job, one inference job per iteration on all inputs, the hidden state passed
  back through the host; writes the `--states` file and `<out>.jobs.json` (schema 1). The account comes from
  `QAIHUB_CLIENT_INI`. Time per iteration is `estimated_inference_time` (microseconds) of the inference job's profile.
- Measured on the Galaxy S25, account acct3, tiny_looped: QNN and TFLite give identical states (every operation on
  the NPU), cosine 0.999972 after iteration 2, 0.040 to 0.046 ms per iteration against 0.0070 ms on the laptop CPU.
- Jobs used: 3 compile (jgkwkz0yg lost its id to a JSON bug, since fixed; jgl9qn8eg; j5w0rorjp), 4 inference.
- s25_maze_check reproduced (branch `aihub-int-inputs`, 2026-12-01). The device run now quantizes a float feed for
  an integer input with the scale and zero point of the compiled model's `input_spec`, and dequantizes integer
  outputs with `output_spec`; for jp1nk97kg these equal the research `io_enc_w8a8rope16.json`. `device_run` takes
  `compile_job=` to use a finished compile (library only, no flag). Run: `plan/experiments/s25_maze_check.py`
  (host, device, check), acct3, Galaxy S25, 50 mazes, `stepc_H1.onnx` as the fp32 host graph (host run 46 s).
  Inference j571164v5 and jprmm977g on compile jp1nk97kg (QAIRT 2.45.0.260326154327): cosine 0.8204 after
  iteration 1 and 0.7685 after iteration 2 (recorded on the acct2 chain: 0.820 and 0.769); fail at 0.8207; output
  agreement 0.8864. Time per iteration 17.595 and 18.145 ms (recorded profile job: 17.753 ms).
- The flag is `--toolchain qnn|tflite` (glossary term). The job file records the QAIRT version from the compiled
  model's metadata (jgl9qn8eg: 2.51.0.260929181845); AI Hub gives no version for a TFLite compile (null).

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

## Quickstart decisions (Steven, 2026-11-29)
- `firstlight check SPEC BUILD -i inputs.npz -t THRESHOLD`; the threshold is a required flag; the quickstart passes
  0.8557 (the GPU threshold) until an ONNX Runtime threshold is calibrated.
- `examples/deepthinking_maze/` (4.6 MB) is in the repo.
- The CI gate gap is approved.

## Interface decisions after the quickstart reviews (Steven, 2026-11-29)
- `firstlight check` without `-t` prints the cosine with no verdict; `firstlight calibrate` sets a threshold from
  builds known to be correct.
- The verdict line also gives the cosine after iteration 1 and the lowest cosine of one input; with `--labels`,
  the accuracy of the reference and the build at the limit.
- The check no longer needs `logits`, `halt` or `limit`; an optional `classes_axis` fixes the class axis; `--states`
  takes hidden states made on a device.
- Licence Apache-2.0, with a BibTeX block for the paper.

## Decisions Steven has made (2026-11-30)
- Approved all four: `firstlight replay` (each signal's misses on the held-out records); a real device demo from a
  slice of the S25 Maze w8a8 build's states, run with `--states`; output agreement on by default, its threshold
  set by `calibrate`; no default threshold for a user's own model (calibrate first).
- No edge device until Wednesday 2026-12-02; work that needs no device continues (simpler user path, AI Hub backend
  code against remote jobs).

## Waiting on Steven
- Decided (Steven, 2026-12-02, "i approve all"): the README changes from both PI reviews (opening with the 24 to
  150 times lever and the shipped thresholds; one-sentence place in Intelligence per Iteration; degraded-build limit
  in one line; ONNX Runtime has no shipped threshold; the first run downloads the 37 MB Maze graph). The first run
  keeps -t 0.8207 --agreement 0.7998: its states predate the toolchain record, and no inferred QAIRT version is
  written into a record. Deferred: releasing the hidden states; a spec with thresholds for several toolchains.
- Decided (Steven, 2026-12-01, "do your recs"): the six README changes from the PI reviews (new opening; the lever in
  the opening; the S25 w8a8_t case as the first run; the shipped records presented as the benchmark with how to score a
  detector; the check placed inside the cost idea, pricing and repair named as outside this release; cut "The arXiv link
  follows."). No default threshold was kept at first, but that rested on my wrong statement that carrying the paper's
  thresholds to a new model was unmeasured; silent_faults.tex lines 47-48 measure it (a fourth model, three new
  precisions, new devices; no miss, no false alarm). Closed (Steven, 2026-12-02): defaults per toolchain version,
  exact version match. `firstlight.DEFAULTS`: QNN at QAIRT 2.45.0 (cosine 0.8207, agreement 0.7998, 65 correct
  first-set phone builds) and TensorRT 10.13.3.9 (cosine 0.8557, agreement 0.3850, the lowest `agree_loop2` of
  the 29 correct L40S builds), unrounded. `check` takes -t, then the spec's thresholds, then the default of the
  toolchain and release recorded with the --states file (a QAIRT build stamp after the release is allowed), and
  otherwise exits 2 with the calibrate command. readme-pitch merged with it.
- Defaults keyed by (toolchain, release) since 2026-12-04 (f592dc6). Thresholds that `calibrate` writes record the
  toolchain and version; `check` exits 2 on states of another one, warns when either side records none, and `-t`
  skips the comparison. QAIRT 2.51.0 has the 2.45.0 values as its default: on 9 S24 and S25 builds compiled with
  2.51 (4 correct, 5 broken, labels measured at iteration 8), correct builds scored cosine 0.8753 or more and broken
  ones 0.7697 or less; agreement alone does not separate them (broken maze builds reach 0.886). Record:
  `plan/experiments/qairt_251_threshold.md`.
- Device backend persona reviews (2026-12-01): both NOT YET. Shared fixes are in progress on branch device-review.
  Steven's call: the S25 Maze demo cannot run for an outsider while the HRM graph is private (its checkpoint states no
  license). Options: ask Sapient and publish; or ship a broken build of a model whose license allows release.
- Decided (Steven, 2026-12-01, "do your recommendations for all 3"): merge fa1fe83 (thresholds stored in the spec,
  inputs.npz default); host the fp32 Maze graph on Hugging Face; add integer inputs to the AI Hub backend for the S25
  Maze check. The graph comes from sapientinc/HRM-checkpoint-maze-30x30-hard, which states no license.
- Resolved (Steven, 2026-12-01): the repo stevenkolawole/firstlight-examples (hrm_maze/step.onnx) is public, with a
  model card that credits Sapient (HRM code Apache-2.0; the checkpoint states no license). fetch_graph.py downloads it
  with no token (md5 dfe3c026985242fa34919ad2504749df, checked 2026-12-01).
- Correction (2026-12-01): the live S25 Maze build w8a8rope16 (jp1nk97kg) is in the first phone set, not the held-out
  set, so "a held-out phone build's verdict reproduces live" is open again. The held-out S25 Maze build that output
  agreement misses is w8a8_t (cosine 0.7677, agreement 0.8865), a different build.
- Closed (2026-12-02): w8a8_t ran live on the Galaxy S25 from its recorded acct3 compile jgdyo9vlg (QAIRT 2.45):
  cosine 0.7677 and agreement 0.8865 on 50 mazes, the same as the record; `firstlight check` with no -t failed it at
  the QAIRT 2.45.0 default 0.8207 (branch heldout-live, plan/progress.yaml).
- Resolved (Steven, 2026-11-29): the paper's phone output-agreement baseline mixed agreement and disagreement. The check
  table, its script and the sentence in silent_faults.tex are corrected (EdgeTTC_MLSys 0ee45d9: 5 of 47 at iteration 2;
  26 of 47 and 4 correct flagged at iteration 1), and so are the target and the README (ed6b516).
- Quickstart: the ONNX Runtime threshold (proposed: no default; the docs pass 0.8557, the GPU threshold, until an
  ORT threshold is calibrated), the hosting of the 4.7 MB example, and the command's name and flags.
  "Host run" is fp32 by definition, and the command runs the build through `host_run` too: a term to settle.
- Maze's unit of an iteration: settled, no problem (2026-11-29). One call of `edge/assets/maze/stepc_H3_op13.onnx`
  equals three chained calls of `h1_exports_unused/maze/stepc_H1_op13.onnx` (difference 0.0 on every output, puzzles
  0, 1, 3), and every operation of the three-cycle graph feeds its outputs. The research Maze reference
  `edge/assets/maze/host_fp32.npz` is an 8-call run of the one-cycle graph (`aihub_infer.py` builds it from
  `stepc_H1`). An earlier note here said the two graphs matched call for call: that was wrong, because it compared
  the one-cycle run against that reference believing the reference was three-cycle.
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
