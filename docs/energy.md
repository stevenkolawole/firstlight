# Energy per iteration

Measure the energy of a TensorRT build on the local NVIDIA GPU. A looped model's cost is its
iterations, so the energy of one iteration prices any run of it ([pricing](pricing.md)).

```bash
firstlight energy SPEC BUILD --toolchain tensorrt --precision fp16 -n 40000
```

The command runs three repeats at batch size 1, each after a 10-second warm-up. It reports
millijoules per iteration, time per iteration, and mean power from the whole GPU's NVML
counter. One iteration is one graph call. The measurement includes idle power.

Pass `--engine FILE` to reuse a compiled engine. `firstlight energy --help` lists all options.
