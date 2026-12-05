# Repair on a Galaxy S25: 5 fp32 iterations take a broken Maze build from 0 to 44 of 50

The QNN build `w8a8rope16` of the Maze HRM model solves 0 of 50 mazes on a Galaxy S25, after each
of its 16 iterations. `firstlight repair` continues the run from the device's last hidden state
with fp32 iterations on the host, under ONNX Runtime.

Mazes solved, of 50, after each fp32 iteration:

| fp32 iterations start from | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| The state after device iteration 16 | 2 | 30 | 39 | 43 | 44 | 43 |
| The state after device iteration 2, straight after the check | 0 | 21 | 39 | 41 | 43 | 43 |
| The paper: fp32 iterations on the phone, with its halting rule | 2 | 30 | 39 | 43 | 44 | 44 |

The paper lets a maze leave the device run when the model's halting output is above 0 (8 mazes
after iteration 6, the other 42 at the cap of 16). With that rule the host run gives the paper's
six numbers. The device answers after each of the 16 iterations equal the paper's at every cell.
One device iteration takes 17.4 to 18.1 ms.

```bash
firstlight device SPEC BUILD -o RUN.npz --device "Samsung Galaxy S25" --iterations 16
firstlight repair SPEC --states RUN.npz -k 5 --answers ANSWERS.npz
```

## Files

- `s25_maze_repair.json`: the solved counts and the comparison with the paper's run.
- `s25_maze_repair.jobs.json`: the AI Hub jobs (Galaxy S25, QAIRT 2.45.0).
