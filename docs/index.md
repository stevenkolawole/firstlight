# FirstLight

FirstLight catches faulty builds of looped models that compile and run. It compares a build's
internal state with a full-precision reference after two iterations.

## Try it on CPU

Run the check on two bundled INT8 builds of the DeepThinking maze solver. Each score is the cosine
similarity after two iterations on 10 inputs. The example uses a cutoff of `0.8557`.

<div class="cpu-demo-results" role="group" aria-label="Example results">
  <div class="cpu-demo-result">
    <strong>Pass</strong>
    <span>ONNX Runtime quantizer</span>
    <code>0.9984</code>
  </div>
  <div class="cpu-demo-result cpu-demo-fail">
    <strong>Fail</strong>
    <span>Symmetric INT8 build</span>
    <code>0.0558</code>
  </div>
</div>
<details class="cpu-demo-commands">
  <summary>Install and run the demo</summary>

```{include} ../README.md
:start-after: "## Quickstart"
:end-before: "## How it works"
```

</details>

## Results on held-out builds

On the paper's held-out phone and A100 builds, the check caught 63 of 63 broken builds and
flagged 0 of 52 correct ones. Run `firstlight replay` to reproduce the comparison.

```{image} figures/check_trajectory.png
:alt: After two iterations, the cosine scores of broken phone and GPU builds fall below the check threshold.
:width: 520px
```

## Guides

| Page | Use it to |
|---|---|
| [Check on a device](device.md) | Run a build on a phone or a GPU and check it. |
| [Reference](reference.md) | Describe a model, export it, set thresholds, read the file formats. |
| [Benchmark](dataset.md) | Score a detector on the held-out builds, or download hidden states. |
| [Energy](energy.md) | Measure the energy of one iteration. |
| [Pricing](pricing.md) | Estimate energy per correct answer or accuracy within a time budget. |
| [Repair](repair.md) | Recover answers from a broken build with fp32 iterations on the host. |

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
