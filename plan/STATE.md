# State (resume here)

Updated 2026-11-28. Phase: planning; no tool code exists.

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
- Benchmark on Hugging Face; raw states go to a private Hugging Face dataset first (approved).
- Text: STE where the reader acts or looks up, the writing guide elsewhere (`docs/style-map.md`). The STE skill is
  installed at `~/.claude/skills/simplified-technical-english/`.
- Held until outside demand: fault diagnosis, the toolchain-version tracker, TFLite Micro.

## Measured so far
- Four targets replay from local records (script inline in the session, to be the first test): both thresholds,
  held-out phones 47 of 47 broken caught and 0 of 24 correct flagged, A100 16 of 16 and 0 of 28.
- p4d holds about 5 GB of graphs and host references, no device states; all can be rebuilt.
- Babel `$HOME/aihub_faults`: 274 MB of records for 107 phone chains, 84 packed. The packed states (every one of 8
  iterations, 100 inputs) are under `/data/user_data/skolawol/aihub_faults/`. `$HOME` has 7.3 GB free.
- IPW's monitor has no Jetson collector and needs Python 3.13, Rust and protoc; not used as the base.

## Running
- Babel job 11317866: lists `/data` sizes into `~/inventory.out` (ends with INVENTORY_DONE).
- Two reading agents: related tools and MLPerf; code standards from the Catalyst repos (becomes `plan/STANDARDS.md`).

## Next
1. Read `~/inventory.out`; plan the extraction of iterations 1 and 2 (gap `state_inventory`).
2. `plan/STANDARDS.md` is written (citations spot-checked against the fetched files); Steven reviews it.
3. Run `plan/experiments/non_looped_check.md`.
4. Steven reviews `plan/LOOP.md`, `plan/targets.yaml`, `plan/gaps.yaml`, `docs/glossary.md`, `docs/style-map.md`,
   then types `/loop`.

## Waiting on Steven
- Review of the files in item 4; approval of the `proposed` gaps.
- The AI Hub daily limit (default written in LOOP.md: 40 compile and 40 inference jobs).
- The experiment's specific models (DeiT-Tiny, SmolLM2-135M, MiniLM-L6), devices and label rule: proposed in the spec.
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
