# FirstLight documentation

FirstLight catches builds of looped models that compile and run but answer wrongly. It compares a
build's hidden state with the fp32 model's after two iterations. Start with the
[quickstart](../README.md#quickstart).

| Page | Use it to |
|---|---|
| [Check on a device](device.md) | Run a build on a phone or a GPU and check it. |
| [Reference](reference.md) | Describe a model, export it, set thresholds, read the file formats. |
| [Benchmark](dataset.md) | Score a detector on the held-out builds, or download hidden states. |
| [Energy](energy.md) | Measure the energy of one iteration. |
| [Pricing](pricing.md) | Estimate energy per correct answer or accuracy within a time budget. |
| [Repair](repair.md) | Recover answers from a broken build with fp32 iterations on the host. |

`index.md` is the front page of the built site (`sphinx-build docs docs/_build`).
