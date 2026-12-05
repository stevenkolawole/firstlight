<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg">
  <img src="docs/_static/logo-light.svg" alt="FirstLight" width="380">
</picture>

**Catch a silently broken build of a looped model in two iterations, with no labels.**

[![tests](https://github.com/stevenkolawole/firstlight/actions/workflows/test.yml/badge.svg)](https://github.com/stevenkolawole/firstlight/actions/workflows/test.yml)
[![paper](https://img.shields.io/badge/arXiv-2611.39471-b31b1b)](https://arxiv.org/abs/2611.39471)
[![data](https://img.shields.io/badge/data-Hugging%20Face-ffcc4d)](https://huggingface.co/datasets/stevenkolawole/firstlight-raw)
[![python](https://img.shields.io/badge/python-3.10%2B-12877F)](pyproject.toml)
[![license](https://img.shields.io/badge/license-Apache%202.0-1F4E79)](LICENSE)

[Quickstart](#quickstart) · [Your own build](#check-your-own-build) · [Docs](docs/index.md) · [Benchmark](docs/dataset.md) · [Paper](https://arxiv.org/abs/2611.39471)

</div>

## Why

Looped models such as TRM, HRM and DeepThinking apply one block many times, and each pass (an iteration) updates a hidden state. When a compiler or a
quantizer gets one operation of that block wrong, the error repeats at every iteration. The build
still runs without an error, and it answers nothing correctly: 94 of the 280 builds in
[our study](https://arxiv.org/abs/2611.39471) did, under QNN, TensorRT and ONNX Runtime.

Finding such a build by scoring its answers needs labels and the full loop, up to 300 iterations.
FirstLight needs 2 iterations and no labels.

## How it works

<p align="center">
  <img src="docs/figures/check_trajectory.png" alt="Cosine of a build's hidden state with the fp32 model's, by iteration" width="520">
</p>

FirstLight runs 2 iterations of the build on the device and compares its hidden state with the
fp32 model's by cosine. After iteration 2, every broken build is farther from the fp32 model than
any correct build, so one threshold per toolchain version separates them.

On held-out builds from the paper:

| Signal after iteration 2 | Broken phone builds missed, of 47 | Broken A100 builds missed, of 16 |
|---|:---:|:---:|
| **Hidden state (FirstLight)** | **0** | **0** |
| Output agreement | 5 | 8 |

No correct build was flagged (0 of 52). `firstlight replay` prints this comparison from the shipped
records.

> [!NOTE]
> The check also catches compiler regressions. A Sudoku-MLP build that is correct under QAIRT 2.45
> solves 0 of 100 puzzles under QAIRT 2.51, and the check fails it
> ([record](plan/experiments/qairt_251_threshold.md)).

## Quickstart

Check a broken INT8 build of the DeepThinking maze solver on your CPU. The model and inputs are in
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

The check reports `fail` and exits with code 1. Its first line:

```text
fail  cosine 0.0558  threshold 0.8557  margin -0.7999  (iteration 2, 10 inputs)  fails on: cosine
```

The build's hidden state has a cosine of 0.0558 with the fp32 model's, far below the threshold, so
the build is broken. `-t` sets the threshold by hand: a host run under ONNX Runtime has no shipped
one, so this example borrows the TensorRT value. The fp32 graph
`examples/deepthinking_maze/step.onnx` passes the same check.

## Check your own build

1. **Describe the model.** A `spec.json` next to an ONNX graph of one iteration;
   [`firstlight.export`](docs/reference.md#export-from-pytorch) writes both from PyTorch.
2. **Run the build on the device,** a phone through Qualcomm AI Hub or a local NVIDIA GPU with
   TensorRT ([device guide](docs/device.md)):

   ```bash
   firstlight device SPEC BUILD -o STATES.npz --device "Samsung Galaxy S25"
   ```

3. **Check the states it returned:**

   ```bash
   firstlight check SPEC --states STATES.npz
   ```

Thresholds ship for QNN (QAIRT 2.45 and 2.51) and TensorRT 10.13.3.9
([values](docs/reference.md#default-thresholds)). For any other toolchain version, set one from
known-good builds with [`firstlight calibrate`](docs/reference.md#calibrate).

## More

| | |
|---|---|
| [Device guide](docs/device.md) | Run a build on a phone or a GPU, with a Galaxy S25 build that output agreement passes. |
| [Reference](docs/reference.md) | Model spec, export, thresholds, file formats and exit codes. |
| [Benchmark](docs/dataset.md) | Labels and scores of all 280 builds; score your own detector; download the hidden states. |
| [GitHub Action](docs/reference.md#github-action) | Fail a workflow when a build fails the check. |
| [Energy](docs/energy.md), [pricing](docs/pricing.md), [repair](docs/repair.md) | Energy per iteration, cost per correct answer, and recovery of a broken build. |
| [Contributing](CONTRIBUTING.md) | Add a threshold for your toolchain version, or rows to the benchmark. |

## Citation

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
