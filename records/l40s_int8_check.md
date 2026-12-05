# TensorRT on an L40S: the check on a live GPU

`firstlight device --toolchain tensorrt` built two engines of the DeepThinking maze example on one
NVIDIA L40S with TensorRT 10.13.3.9 and ran 2 iterations on each of the 10 inputs.
`firstlight check` then used the shipped TensorRT thresholds, with no `-t`.

| Build | Cosine after iteration 2 | Output agreement | Verdict | Exit code |
|---|---:|---:|---|---:|
| fp16 (`step.onnx`) | 1.0000 | above 0.3850 | pass | 0 |
| INT8 (`builds/w8a8_sym.onnx`) | 0.0465 | 0.1840 | fail | 1 |

The INT8 build fails on both signals: cosine 0.0465 against the threshold 0.8557, and output
agreement 0.1840 against 0.3850.

```
pass  cosine 1.0000  threshold 0.8557  margin +0.1443  (iteration 2, 10 inputs)
fail  cosine 0.0465  threshold 0.8557  margin -0.8092  (iteration 2, 10 inputs)  fails on: cosine, output agreement
output agreement 0.1840 (iteration 2, all positions)  threshold 0.3850  margin -0.2010
```

`l40s_int8_check/` holds the two engine records (TensorRT version, GPU, build digest).
