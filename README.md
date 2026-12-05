<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg">
  <img src="docs/_static/logo-light.svg" alt="FirstLight" width="380">
</picture>

**Check, price and repair a looped model on the device, in a few iterations.**

[![paper](https://img.shields.io/badge/arXiv-2611.39471-b31b1b)](https://arxiv.org/abs/2611.39471)
[![data](https://img.shields.io/badge/data-Hugging%20Face-ffcc4d)](https://huggingface.co/datasets/stevenkolawole/firstlight-raw)
[![docs](https://img.shields.io/badge/docs-online-2B7A8C)](https://stevenkolawole.github.io/firstlight/)
[![PyPI](https://img.shields.io/pypi/v/firstlight)](https://pypi.org/project/firstlight/)
[![python](https://img.shields.io/badge/python-3.10%2B-12877F)](pyproject.toml)
[![license](https://img.shields.io/badge/license-Apache%202.0-1F4E79)](LICENSE)

[Quickstart](#quickstart) · [Your own build](#check-your-own-build) · [Docs](https://stevenkolawole.github.io/firstlight/) · [Benchmark](docs/dataset.md) · [Paper](https://arxiv.org/abs/2611.39471)

</div>

## Why

A looped model reuses the same block of weights and carries a hidden state from one iteration
to the next. A compiled build can run without errors and still give wrong answers. In
[our study](https://arxiv.org/abs/2611.39471), 94 of 280 builds fell below half their reference
accuracy, and neither a parameter count nor FLOPs say what a run costs on a device. FirstLight
measures both on the device itself, from a few iterations of the build.

| | The question | How FirstLight answers it |
|---|---|---|
| **[Check](docs/device.md)** | Does this build compute the right thing? | It runs 2 iterations and compares the hidden state with the original model's. No labelled data is needed. |
| **[Price](docs/pricing.md)** | What will a run cost on this device? | It measures the energy and time of one iteration. Multiplied by the iterations the model needs, that gives the energy per answer and the accuracy within a time budget. |
| **[Repair](docs/repair.md)** | Can a broken build still be used? | It continues the run from the device's state with a few full-precision iterations. On a Galaxy S25 this took a broken Maze build from 0 to 44 of 50 mazes solved. |

## Quickstart

Check two bundled INT8 builds of the DeepThinking maze solver on your CPU. Use Python 3.10 or
later. The commands pass an explicit cutoff from the paper's TensorRT experiment. A host run
under ONNX Runtime needs a supplied or calibrated threshold.

```bash
git clone https://github.com/stevenkolawole/firstlight.git
cd firstlight
python -m venv .venv
.venv/bin/python -m pip install .
```

Check the build from ONNX Runtime's quantizer.

```bash
.venv/bin/firstlight check examples/deepthinking_maze/spec.json \
    examples/deepthinking_maze/builds/w8a8_ort.onnx -t 0.8557
```

The build passes. Its hidden state is close to the full-precision reference.

```text
pass  cosine 0.9984  threshold 0.8557  margin +0.1427  (iteration 2, 10 inputs)
```

Check the second build with the same cutoff.

```bash
.venv/bin/firstlight check examples/deepthinking_maze/spec.json \
    examples/deepthinking_maze/builds/w8a8_sym.onnx -t 0.8557
```

The build fails the check (exit code 1). Its similarity to the reference falls below the cutoff.

```text
fail  cosine 0.0558  threshold 0.8557  margin -0.7999  (iteration 2, 10 inputs)  fails on: cosine
```

## How it works

<p align="center">
  <img src="docs/figures/check_trajectory.png" alt="Cosine of a build's hidden state with the fp32 model's, by iteration" width="520">
</p>

FirstLight runs two iterations of a build on the device and scores how closely its hidden
state matches the full-precision model's. The second-iteration cosine score separated
broken and correct builds within each of the paper's held-out sets.

| Signal after iteration 2 | Broken phone builds missed, of 47 | Broken A100 builds missed, of 16 |
|---|:---:|:---:|
| **Hidden state (FirstLight)** | **0** | **0** |
| Output agreement | 5 | 8 |

No correct build was flagged (0 of 52). `firstlight replay` prints this comparison from the shipped
records.

> [!NOTE]
> The check also catches compiler regressions. A Sudoku-MLP build that is correct under QAIRT 2.45
> solves 0 of 100 puzzles under QAIRT 2.51, and the check fails it
> ([record](records/qairt_251_threshold.md)).

## Check your own build

1. **Describe the model.** A `spec.json` next to an ONNX graph of one iteration;
   [`firstlight.export`](docs/reference.md#export-from-pytorch) writes both from PyTorch.
2. **Run the build on the device,** a phone through Qualcomm AI Hub or a local NVIDIA GPU with
   TensorRT ([device guide](docs/device.md)):

   ```bash
   firstlight device SPEC BUILD -o STATES.npz --device "Samsung Galaxy S25"
   ```

3. **Check the recorded states.**

   ```bash
   firstlight check SPEC --states STATES.npz
   ```

FirstLight ships [default thresholds](docs/reference.md#default-thresholds) for QNN (QAIRT 2.45 and
2.51) and TensorRT 10.13.3.9, set on the paper's models. For another toolchain version, or to fit
the threshold to your model, [calibrate](docs/reference.md#calibrate) on known-good builds first.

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
