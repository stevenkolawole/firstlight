# Pricing

The paper prices a looped model by the energy of one iteration. A run of n iterations per input, on average, costs
n e per input, where e is the energy of one iteration, and its energy per correct answer is n e / acc(n), with
acc(n) the accuracy of the run (`firstlight.price.cost_per_correct`).

## Replay of the paper's pricing

`firstlight replay pricing` reads `firstlight/data/pricing.json`. It predicts the energy per correct answer of
211 recorded runs from the energy of one iteration, and gives the median error on each device. It also gives the
range of measured energy divided by the FLOP estimate, and the Sudoku-MLP accuracy within 100 ms and 1 s on 36
devices. `tests/test_price.py` compares these numbers with the paper.

```
firstlight replay pricing
```

It prints:

```
cost rule, agx: median error 0.5% over 18 runs
cost rule, l40s: median error 1.7% over 135 runs
cost rule, nano: median error 7.6% over 58 runs
FLOP estimate: measured energy is 1.5x to 97x the estimate over 92 runs
within 100 ms: Sudoku-MLP solves 0% to 78% on 36 devices
within 1000 ms: Sudoku-MLP solves 2% to 78% on 36 devices
```

| File | Records | Fields |
|---|---|---|
| `pricing.json` (`cost`, `budget`) | 211 energy runs on the Jetson Nano, Jetson AGX and L40S; 36 devices timed on Sudoku-MLP | `mean_steps`, `acc`, `J_per_correct` per run and the anchor's `mJ_per_step`; the host curve and `ms_per_iteration` per device |

`pricing.json` is under CC BY 4.0, as are the other records in `firstlight/data/`.

## Accuracy within a time budget

To read the accuracy within a budget for your model, give the host accuracy after each iteration (the
`accuracy` of `host_run`) and the measured time of one iteration (`firstlight device` prints it):

```python
from firstlight.price import within_budget

iterations, accuracy = within_budget(curve, ms_per_iteration=26.0, budget_ms=1000.0)
```

The device runs as many iterations as fit in the budget, at most the last iteration of the curve. A correct
build then has the host's accuracy after that many iterations.

The energy of one iteration on an NVIDIA GPU comes from `firstlight energy` ([energy.md](energy.md)).
