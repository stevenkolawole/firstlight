---
hide-toc: true
---

# Check, price and repair a looped model on the device, in a few iterations

<p class="fl-lede">A looped model compiled for a phone or a GPU can run without an error and still
answer wrongly, and neither its parameter count nor its FLOPs say what a run will cost there.
FirstLight measures both on the device itself, from a few iterations of the build.</p>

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
| **[Check](device.md)** | Does this build compute the right thing? | It runs 2 iterations and compares the hidden state with the original model's. No labelled data is needed. |
| **[Price](pricing.md)** | What will a run cost on this device? | It measures the [energy](energy.md) and time of one iteration. Multiplied by the iterations the model needs, that gives the energy per answer and the accuracy within a time budget. |
| **[Repair](repair.md)** | Can a broken build still be used? | It continues the run from the device's state with a few full-precision iterations. On a Galaxy S25 this took a broken Maze build from 0 to 44 of 50 mazes solved. |

## The check, on a real maze

<div class="fl-mazes">
<div class="fl-maze"><canvas id="fl-c0" width="540" height="540"></canvas><h3>The original model</h3><div class="fl-st" id="fl-s0"></div><span class="fl-out">fp32, the reference</span></div>
<div class="fl-maze"><canvas id="fl-c1" width="540" height="540"></canvas><h3>INT8 build A</h3><div class="fl-st" id="fl-s1"></div><span class="fl-out"><b class="fl-pass">pass</b>  cosine 0.9984
threshold 0.8557</span></div>
<div class="fl-maze"><canvas id="fl-c2" width="540" height="540"></canvas><h3>INT8 build B</h3><div class="fl-st" id="fl-s2"></div><span class="fl-out"><b class="fl-fail">fail</b>  cosine 0.0558
threshold 0.8557</span></div>
</div>
<div class="fl-bar"><button id="fl-play" type="button">Pause</button><input id="fl-it" type="range" min="1" max="60" value="1" aria-label="Iteration"><span id="fl-lab"></span></div>
<script src="_static/maze-demo.js" defer></script>

One maze-solving network, run three ways on a maze from the bundled example. The colour is the
network's own belief, cell by cell, that a corridor lies on the route from the dark dot to the
ring. It repeats one computation, first spreading through the maze and then pruning dead ends,
and has the route after 44 iterations. Both INT8 builds run without an error. Build B never
settles: its beliefs flicker across the whole maze and no route appears. The lines under each maze are what `firstlight check` prints after 2 iterations, before
either build has an answer to judge.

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

Then price it, or repair it if the check fails:

```
firstlight energy SPEC BUILD --toolchain tensorrt --precision fp16 -n 40000
firstlight repair SPEC --states STATES.npz -k 5 --answers ANSWERS.npz
```

`SPEC` describes the model: a `spec.json` next to an ONNX graph of one iteration, which
[`firstlight.export`](reference.md#export-from-pytorch) writes from PyTorch. `device` runs the
build on a phone through Qualcomm AI Hub, or on a local NVIDIA GPU with TensorRT
([device guide](device.md)). Thresholds ship for QNN (QAIRT 2.45 and 2.51) and TensorRT
10.13.3.9; for another version, [calibrate](reference.md#calibrate) on known-good builds.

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
