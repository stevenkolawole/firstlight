# Contributing

Open a GitHub issue before submitting a threshold or benchmark rows. Use the **Threshold for a
toolchain version** template for thresholds.

- **Thresholds.** [Calibrate](docs/reference.md#calibrate) on at least 10 known-good builds made with
  the same toolchain version. Include the exact version, device, build accuracies, calibration
  output, and a link to the states. Add the new entry to `DEFAULTS` in `firstlight/check.py` with
  a test.
- **Benchmark rows.** Include the device, toolchain, model, precision, accuracy ratio, label, and
  available signals. Follow the [row schema](docs/dataset.md#record-format) and set each row's
  `source` field to the issue number, for example `"source": "issue 12"`.

For code changes, install `.[test]` and run `python -m pytest -q` and `ruff check firstlight tests`.
