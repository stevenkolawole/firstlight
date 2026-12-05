# FirstLight

**Catch a silently broken build of a looped model in two iterations, with no labels.**

Looped models such as TRM, HRM and DeepThinking apply one block many times. When a compiler or a
quantizer gets one operation of that block wrong, the error repeats at every iteration: the build
runs without an error and answers nothing correctly. FirstLight runs 2 iterations of the build on
the device and compares its hidden state with the fp32 model's by cosine.

```{image} figures/check_trajectory.png
:alt: Cosine of a build's hidden state with the fp32 model's, by iteration
:width: 520px
```

On held-out builds from the paper, the check caught 63 of 63 broken phone and A100 builds and
flagged 0 of 52 correct ones. `firstlight replay` prints the comparison.

| Page | Use it to |
|---|---|
| [Check on a device](device.md) | Run a build on a phone or a GPU and check it. |
| [Reference](reference.md) | Describe a model, export it, set thresholds, read the file formats. |
| [Benchmark](dataset.md) | Score a detector on the paper's 280 builds, or download their hidden states. |
| [Energy](energy.md) | Measure the energy of one iteration. |
| [Pricing](pricing.md) | Turn iterations into energy and time per correct answer. |
| [Repair](repair.md) | Recover answers from a broken build with fp32 iterations on the host. |

Papers: [Intelligence per Iteration: Auditing the Inference Cost of Looped Models on Edge Devices](https://arxiv.org/abs/2611.39471)
and the companion work [A Tilted Bowl Is Not a Slippery Slope: Compressing Looped Models](https://arxiv.org/abs/2609.39277).

```{toctree}
:hidden:

device
reference
dataset
energy
pricing
repair
```
