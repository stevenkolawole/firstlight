---
hide-toc: true
---

# Check, price and repair looped models

<p class="fl-lede">A compiled looped model can run and still give wrong answers, and its FLOPs do
not say what a run costs on a device. From a few iterations on the device, FirstLight checks the
build against a full-precision reference, prices a run, and repairs a build that fails.</p>

(the-check-on-a-real-maze)=
## Check and repair, on a real maze

A recorded CPU replay of the bundled DeepThinking maze.

<div class="fl-replay">
<div class="fl-build">
<label for="fl-build">Build</label>
<select id="fl-build" aria-controls="fl-mazes">
  <option value="0">Full-precision reference</option>
  <option value="1">INT8 build A</option>
  <option value="2">INT8 build B</option>
  <option value="3">Build B, repaired</option>
</select>
</div>
<div class="fl-mazes" id="fl-mazes">
<div class="fl-maze fl-selected"><canvas id="fl-c0" width="540" height="540" role="img" aria-label="Predicted route for the full-precision reference"></canvas><h3>The original model</h3><div class="fl-st" id="fl-s0"></div><span class="fl-out">fp32, the reference</span></div>
<div class="fl-maze"><canvas id="fl-c1" width="540" height="540" role="img" aria-label="Predicted route for INT8 build A"></canvas><h3>INT8 build A</h3><div class="fl-st" id="fl-s1"></div><span class="fl-out"><b class="fl-pass">pass</b>  cosine 0.9984
threshold 0.8557</span></div>
<div class="fl-maze"><canvas id="fl-c2" width="540" height="540" role="img" aria-label="Predicted route for INT8 build B"></canvas><h3>INT8 build B</h3><div class="fl-st" id="fl-s2"></div><span class="fl-out"><b class="fl-fail">fail</b>  cosine 0.0558
threshold 0.8557</span></div>
<div class="fl-maze"><canvas id="fl-c3" width="540" height="540" role="img" aria-label="Predicted route for build B after switching to full precision"></canvas><h3>Build B, repaired</h3><div class="fl-st" id="fl-s3"></div><span class="fl-out">after iteration 2,
continues in full precision</span></div>
</div>
<div class="fl-bar"><button id="fl-play" type="button">Pause</button><input id="fl-it" type="range" min="1" max="60" value="1" aria-label="Iteration"><span id="fl-lab"></span></div>
</div>
<script src="_static/maze-demo.js" defer></script>

The colour shows each build's predicted probability that a cell lies on the route from the
dark dot to the ring. The reference and build A find the route at iteration 44. Build B fails the
check at iteration 2 and finishes the 60-iteration replay without a route. The repair run switches
from build B's state at iteration 2 to full precision and finds the route at iteration 48.

```
pip install firstlight
```

<div class="fl-actions">
<a class="fl-primary" href="#check-your-own-build">Get started</a>
<a href="https://github.com/stevenkolawole/firstlight">GitHub</a>
<a href="https://arxiv.org/abs/2611.39471">Paper</a>
</div>

## What it measures

| | The question | How FirstLight answers it |
|---|---|---|
| **[Check](device.md)** | Does this build compute the right thing? | Compare the hidden states returned by the device after two iterations with the full-precision reference. |
| **[Price](pricing.md)** | What will a run cost? | [Measure energy and time per iteration](energy.md) on a local NVIDIA GPU with TensorRT. Estimate energy per correct answer or accuracy within a time budget. |
| **[Repair](repair.md)** | Can a broken build still be used? | Resume from the device's last state in full precision on the host. Five host iterations took a broken Galaxy S25 build from 0 to 44 of 50 mazes solved. |

## Why builds break without an error

Some models think in loops. They apply one small network to their own working memory, the hidden
state, again and again, and the answer improves with each pass, the way the route above fills in.
A small model can solve hard puzzles this way, which suits phones and other small devices.

To run on a device, the model is converted and compressed for that device's chip. That step
sometimes damages one operation. Nothing crashes and no warning appears, but because the loop
repeats the damaged operation on every pass, the answers come out wrong. Of the 280 device builds
in our study, 94 were broken like this.

Finding such a build by checking its answers needs solved examples and the full loop, up to 300
iterations. The hidden state shows the damage much sooner: after 2 iterations it has already
left the original model's path. That is what FirstLight measures.

## Check your own build

```
firstlight device SPEC BUILD -o STATES.npz --device "Samsung Galaxy S25"
firstlight check SPEC --states STATES.npz
```

`SPEC` describes the model: a `spec.json` next to an ONNX graph of one iteration, which
[`firstlight.export`](reference.md#export-from-pytorch) writes from PyTorch. `device` runs the
build on a phone through Qualcomm AI Hub, or on a local NVIDIA GPU with TensorRT
([device guide](device.md)). Thresholds ship for QNN (QAIRT 2.45 and 2.51) and TensorRT
10.13.3.9; for another version, [calibrate](reference.md#calibrate) on known-good builds.

Use the [energy guide](energy.md) to measure iteration cost on a local TensorRT GPU. For a failed
phone build, the [repair guide](repair.md) shows how to save the final device state and resume
the run on the host.

To try the check on a CPU first, run the two INT8 builds above from the
[quickstart](https://github.com/stevenkolawole/firstlight#quickstart).

## Does the check work

<div class="fl-numbers">
<div><b>63 of 63</b>broken held-out builds caught, on phones and A100 GPUs</div>
<div><b>0 of 52</b>correct held-out builds flagged</div>
<div><b>13 of 63</b>broken builds that a check on the outputs lets through</div>
</div>

```{image} figures/check_trajectory.png
:alt: Cosine of a build's hidden state with the original model's, by iteration
:width: 520px
```

Each build's match with the original model as the loop runs. Correct builds stay near 1. Broken
builds fall away within two iterations and do not come back. `firstlight replay` prints the
comparison from the shipped records, and the [benchmark](dataset.md) holds all 280 labelled builds
for testing your own detector.

## Paper

FirstLight is the tooling of
[Intelligence per Iteration: Auditing the Inference Cost of Looped Models on Edge Devices](https://arxiv.org/abs/2611.39471)
(Kolawole, Jim, Busoye and Smith, 2026). In the paper, the energy of one iteration predicts the
cost of a run to a median error of at most 8% on each device, where FLOP estimates fall short by up
to 97 times. Companion
work: [A Tilted Bowl Is Not a Slippery Slope: Compressing Looped Models](https://arxiv.org/abs/2609.39277).

```{toctree}
:hidden:

device
reference
dataset
energy
pricing
repair
```
