# Contributing to FirstLight

FirstLight takes two kinds of data from outside groups: a threshold for a new toolchain version, and labelled rows
for new builds or devices. Both start with an issue and end with a pull request.

## A threshold for a toolchain version

The check needs one threshold for each toolchain version. Two ship, for QNN at QAIRT 2.45.0 and TensorRT 10.13.3.9
(`DEFAULTS` in `firstlight/check.py`).

1. Make 10 or more builds of one model with the toolchain version, at different precisions and with different
   quantizers. Run each build on the device to its last iteration and measure its accuracy. A build is correct at
   95% or more of the fp32 model's accuracy.
2. Run 2 iterations of each correct build with `firstlight device`, and give the states files to
   `firstlight calibrate SPEC --states FILE [FILE ...]`. For a toolchain that runs on the host, give the builds
   with `--answers ANSWERS.npz` in place of `--states`, and `calibrate` labels each build by its accuracy.
3. Open an issue with the template "Threshold for a toolchain version". It asks for the exact version string, the
   device, the builds with their accuracy, the `calibrate` output, and the states files or a link to them.
4. After the issue is reviewed, open a pull request that adds the threshold to `DEFAULTS` with a test that replays
   it. `DEFAULTS` holds one version for each toolchain, so a second version of the same toolchain also changes the
   lookup in `default_threshold`.

## Labelled rows

A row is one build: its device, toolchain, model, precision, accuracy ratio, label and signals, in the schema of
`firstlight/data/build_census.json` ([docs/dataset.md](docs/dataset.md)). Open an issue with the same template, then
a pull request that adds the rows. Hidden states after iterations 1 and 2 are welcome with the rows; give a link to
them in the issue.

## Code

Run `python -m pytest -q` and `ruff check firstlight tests` before a pull request. The code follows
`plan/STANDARDS.md`.
