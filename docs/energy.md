# Energy of an iteration

`firstlight energy` builds a graph with TensorRT on the local NVIDIA GPU, runs N iterations at batch size 1 three
times, and reads the GPU's energy counter (NVML) before and after each repeat:

```
firstlight energy SPEC BUILD --toolchain tensorrt --precision fp16 -n 40000
```

It gives the energy of one iteration in mJ for each repeat and their spread, the time of one iteration and the mean
power. The energy is the whole card's, with no idle power subtracted, as in the paper. `--engine FILE` runs an engine
file in place of a build. Other toolchains are refused. An iteration is one call of the graph, as in `check`; a graph
that updates its state k times per call gives the energy of k updates.

Each repeat follows 10 s of the same work, and the engine file goes to `<BUILD stem>_<precision>.engine` in the
current folder. `firstlight energy --help` lists the options.
