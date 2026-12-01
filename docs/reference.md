# Reference

Details of the commands that the [README](../README.md) leaves out.

## Replay

Each threshold was set on other builds: the phone threshold on a first set of phone builds, the A100's on the
builds of an L40S. The numbers are those of the paper (its check table and its section on silent faults).
`firstlight replay` prints the check table of the README from the paper's records, which ship with the
package, and `tests/test_check.py` and `tests/test_replay.py` replay the thresholds and the misses.

## Calibrate

<!-- ste: descriptive -->
With `--answers`, `calibrate` runs the reference and each build to `limit` and gives the accuracy and the label of
each build. A build is correct when its accuracy is 95% or more of the accuracy of the reference (the label rule
of the paper). The threshold is the lowest cosine of the correct builds, rounded down to 4 decimals.
`calibrate` gives the name and the label of each build that it does not use. If no build is correct, it stops with
exit code 2. Without `--answers`, `calibrate` uses each build that you give as a correct build.

`calibrate` gives a warning in each of these conditions:

- It has fewer than 10 correct builds.
- All the cosines are within 0.01 of each other.
- The lowest cosine is below 0.5.
<!-- ste: end -->

On the two builds of the quickstart, run from the working folder `maze/` of the README quickstart,
`calibrate --answers` leaves the broken build out, and warns that one correct build is too few. It runs both
builds to iteration 300, which takes 2 to 3 minutes on a laptop CPU:

```
../.venv/bin/firstlight calibrate spec.json builds/w8a8_ort.onnx builds/w8a8_sym.onnx \
    -i inputs.npz --answers answers.npz
cosine 0.9984  agreement 0.9897  accuracy 10 of 10  correct  builds/w8a8_ort.onnx
cosine 0.0558  agreement 0.1749  accuracy 0 of 10  broken  builds/w8a8_sym.onnx
left out  builds/w8a8_sym.onnx  (broken: accuracy 0 of 10, below 95% of the reference's 10 of 10)
agreement threshold 0.9897  (builds: 1; lowest 0.989738, highest 0.989738; iteration 2, 10 inputs)
threshold 0.9984  (builds: 1; lowest 0.998436, highest 0.998436; iteration 2, 10 inputs)  written to spec.json
check with: firstlight check spec.json BUILD -i inputs.npz --agreement 0.9897 -t 0.9984
warning: only 1 build (fewer than 10). The threshold is only as wide as these builds: ...
warning: the cosines lie within 0.0000 of each other (less than 0.01). The threshold is only as wide as ...
```

The paper's thresholds are 0.8207 for QNN through Qualcomm AI Hub with QAIRT 2.45, set on 65 correct phone builds,
and 0.8557 for TensorRT 10.13.3.9, set on 29 correct L40S builds. They were set on the paper's builds and toolchain
versions, and they are not thresholds for another model.

## Files

<!-- ste: descriptive -->
To check states from a device, give `--states FILE.npz` in place of BUILD. The file holds two arrays,
`iteration_1` and `iteration_2`: the check state after each iteration, with the N inputs on axis 0 and no batch
axis. For the DeepThinking example, each array has the shape (10, 128, 72, 72). With `--states`, FirstLight does
not run the build. `calibrate` also takes `--states` with one file for each build. To get the output agreement
of states from a device, also put the array `predictions` in the file: the answers of the build after iterations
1 and 2, with the shape (2, N, ...) of the answers of the reference.

With `--answers FILE.npz`, `check` also runs the reference and the build to `limit` and gives the accuracy of each.
The file holds one array: the correct answer of each input, with the inputs on axis 0. For a model that gives one
class for each input, the array has the shape (N,). For DeepThinking, whose `logits` have the shape (1, 2, 72, 72)
with the classes on axis 1, the array has the shape (N, 72, 72). A negative answer marks a position that is not
scored, for example a wall of a maze.

A build whose accuracy is less than 50% of the accuracy of the reference fails the check (`fails on: accuracy`),
whatever its cosine. A build between 50% and 95% keeps the verdict of the cosine, and its first line says
`accuracy: degraded`. For the broken DeepThinking build, `--answers examples/deepthinking_maze/answers.npz` adds
the line `accuracy at iteration 300: reference 10 of 10, build 0 of 10`.
<!-- ste: end -->
