# Repair a build

Resume a failed build from its last device state and run more full-precision iterations on the
host. The [Galaxy S25 run](device.md#galaxy-s25-example) demonstrates the failure mode. In a
separate repair run, five host iterations raised a broken QNN Maze build from 0 to 44 of 50
mazes solved. The measurements are in `plan/experiments/s25_maze_repair.md`.

```bash
firstlight device SPEC BUILD -o STATES.npz --device "Samsung Galaxy S25" --iterations LIMIT
firstlight repair SPEC --states STATES.npz -k K --answers ANSWERS.npz -o REPAIRED.npz
```

Use `--iterations` with QNN or TFLite to reach the build's final iteration. Repair needs every
state tensor from that iteration and a reference graph that returns `logits`. The two-iteration
example files contain only the state used by `check`.

`--answers` reports accuracy after the device run and each repair iteration. `-o` saves
predictions under the NPZ key `predictions`. Supply either option or both.
