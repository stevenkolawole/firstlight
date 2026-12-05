# FirstLight

FirstLight checks a compiled looped model by comparing its hidden state with a full-precision
reference after two iterations.

Run `firstlight replay` from an installed copy to reproduce the paper's held-out comparison.
FirstLight caught 63 of 63 broken phone and A100 builds and flagged 0 of 52 correct ones.

- [Check on a device](device.md)
- [Model export, file formats, and thresholds](reference.md)
- [Benchmark and hidden states](dataset.md)
- [Energy](energy.md), [pricing](pricing.md), and [repair](repair.md)

## Papers

- [Intelligence per Iteration: Auditing the Inference Cost of Looped Models on Edge Devices](https://arxiv.org/abs/2611.39471)
- [A Tilted Bowl Is Not a Slippery Slope: Compressing Looped Models](https://arxiv.org/abs/2609.39277)

```{toctree}
:hidden:

device
reference
dataset
energy
pricing
repair
```
