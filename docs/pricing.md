# Pricing a run

Compare builds and devices by what a correct answer costs, in energy and in time.

Multiply the mean iterations per input by the energy per iteration to estimate energy per
input. Divide by accuracy to estimate energy per correct answer.

## Replay the paper

```bash
firstlight replay pricing
```

```text
cost rule, agx: median error 0.5% over 18 runs
cost rule, l40s: median error 1.7% over 135 runs
cost rule, nano: median error 7.6% over 58 runs
FLOP estimate: measured energy is 1.5x to 97x the estimate over 92 runs
within 100 ms: Sudoku-MLP solves 0% to 78% on 36 devices
within 1000 ms: Sudoku-MLP solves 2% to 78% on 36 devices
```

The 211 energy runs and the timing records for 36 devices are in `firstlight/data/pricing.json`.

## Accuracy within a time budget

Give `within_budget` the accuracy after each host iteration and the measured time per
iteration on the target device. It returns the number of iterations that fit in the budget
and the corresponding host accuracy.

```python
from firstlight.price import within_budget

iterations, accuracy = within_budget(curve, ms_per_iteration=26.0, budget_ms=1000.0)
```

Get timing from `firstlight device` and [energy per iteration](energy.md) from `firstlight energy`.
