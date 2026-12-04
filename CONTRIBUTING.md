# Contributing to FirstLight

FirstLight takes two kinds of data from outside groups: a threshold for a new toolchain version, and labelled rows
for new builds or devices. Both start with an issue and end with a pull request.

## A threshold for a toolchain version

The check needs one threshold for each toolchain version. Three ship, for QNN at QAIRT 2.45.0 and 2.51.0 and TensorRT 10.13.3.9
(`DEFAULTS` in `firstlight/check.py`, keyed by toolchain and release).

1. Make 10 or more builds of one model with the toolchain version, at different precisions and with different
   quantizers. Run each build on the device to its last iteration and measure its accuracy. A build is correct at
   95% or more of the fp32 model's accuracy.
2. Run 2 iterations of each correct build with `firstlight device`, and give the states files to
   `firstlight calibrate SPEC --states FILE [FILE ...]`. For a toolchain that runs on the host, give the builds
   with `--answers ANSWERS.npz` in place of `--states`, and `calibrate` labels each build by its accuracy.
3. Open an issue with the template "Threshold for a toolchain version". It asks for the exact version string, the
   device, the builds with their accuracy, the `calibrate` output, and the states files or a link to them.
4. After the issue is reviewed, open a pull request that adds the threshold to `DEFAULTS` as a new
   `(toolchain, release)` entry, with a test that replays it. A new version of a toolchain is a new entry beside
   the old ones, and `default_threshold` picks the entry whose release matches the recorded version.

## Labelled rows

A row is one build: its device, toolchain, model, precision, accuracy ratio, label and signals, in the schema of
`firstlight/data/build_census.json` ([docs/dataset.md](docs/dataset.md)). Open an issue with the same template, then
a pull request that adds the rows. Give each row a `source` field that names the issue, for example `"source": "issue 12"`.
`scripts/build_census.py` rebuilds the rows of the paper from the research records and keeps every row that has a
`source`. Hidden states after iterations 1 and 2 are welcome with the rows; give a link to them in the issue.

## Code

Run `python -m pytest -q` and `ruff check firstlight tests` before a pull request. The code follows
`plan/STANDARDS.md`.
