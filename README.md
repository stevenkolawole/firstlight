# FirstLight

FirstLight checks a compiled looped model in two iterations. It compares the model's hidden state
with a full-precision reference and can flag a broken build without labelled inputs.

[Paper](https://arxiv.org/abs/2611.39471) · [Docs](docs/index.md) · [Data](docs/dataset.md)

On held-out phone and A100 builds from the paper, the check caught 63 of 63 broken builds and
flagged 0 of 52 correct ones. Output agreement alone missed 13 of the broken builds. Run
`firstlight replay` to reproduce the comparison.

It also catches compiler regressions: a Sudoku-MLP build that is correct under QAIRT 2.45 solves 0
of 100 puzzles under QAIRT 2.51, and the check fails it
([record](plan/experiments/qairt_251_threshold.md)).

## Quickstart

Try a broken INT8 build of the DeepThinking maze solver on a CPU. The model and inputs are in
the checkout. Use Python 3.10 or later.

```bash
git clone https://github.com/stevenkolawole/firstlight.git
cd firstlight
python -m venv .venv
.venv/bin/python -m pip install .
```

```bash
.venv/bin/firstlight check examples/deepthinking_maze/spec.json \
    examples/deepthinking_maze/builds/w8a8_sym.onnx -t 0.8557
```

The check should report `fail` (exit code 1).

```text
fail  cosine 0.0558  threshold 0.8557  margin -0.7999  (iteration 2, 10 inputs)  fails on: cosine
```

## Check your own build

[Export one iteration](docs/reference.md#export-from-pytorch) to ONNX, then follow the
[device guide](docs/device.md) to run a build on an AI Hub phone or a local TensorRT GPU. The
guide also shows a Galaxy S25 build that solved 0 of 50 mazes and passed the output agreement
check.

Use [calibration](docs/reference.md#calibrate) to set thresholds on known-good builds for your
model and toolchain version. The [threshold reference](docs/reference.md#default-thresholds)
lists the shipped QNN and TensorRT defaults.

## Benchmark and tools

- [Benchmark and hidden states](docs/dataset.md).
- [Energy](docs/energy.md), [pricing](docs/pricing.md), and [repair](docs/repair.md).
- [GitHub Action](docs/reference.md#github-action) to fail a workflow when a build fails the check.
- [Contributing build records and thresholds](CONTRIBUTING.md).

## Citation and licenses

```bibtex
@misc{kolawole2026intelligence,
  title = {Intelligence per Iteration: Auditing the Inference Cost of Looped Models on Edge Devices},
  author = {Kolawole, Steven and Jim, Pearse and Busoye, Opegbemi M. and Smith, Virginia},
  year = {2026},
  eprint = {2611.39471},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.39471}
}
```

FirstLight code is [Apache 2.0](LICENSE). Benchmark records are [CC BY 4.0](LICENSE-data).
The bundled [DeepThinking example](examples/deepthinking_maze/SOURCES.txt) uses MIT-licensed weights.
