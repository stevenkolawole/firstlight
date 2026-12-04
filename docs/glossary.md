# Glossary

This file gives the approved term for each item in FirstLight. Use only the approved term in code, records, messages, and documentation.
The text of this file is in Simplified Technical English. The terms in this file are technical names.

| Approved term | Meaning | Do not use |
|---|---|---|
| iteration | One application of the repeated block of a model to its hidden state. For TRM and HRM, an iteration is one high-level cycle. | step, loop, cycle, pass |
| hidden state | The tensors that one iteration gives to the subsequent iteration. | carry, latent, z |
| looped model | A model that applies the same block again and again to its hidden state. | recursive model, iterative model |
| toolchain | The software that compiles a model for a device, with its version. Examples: QNN, TensorRT, ONNX Runtime. | backend (for the compiler), runtime (for the compiler) |
| precision | The number format of a build. Examples: fp32, fp16, w8a8. In w8a8, the weights have 8 bits and the activations have 8 bits. | bit width, quantization level |
| `w8a8rope16`, `w8a8_t` | Two Maze build names that look alike. `w8a8rope16` is the w8a8 build with its rotary embedding kept at 16 bits. `w8a8_t` is the w8a8 build with one weight scale for each weight matrix (per tensor), where the plain w8a8 build has one for each output channel. | |
| build | One model that one toolchain compiled for one device at one precision. | engine, artifact, binary, variant |
| engine file | The file in which TensorRT keeps a build. It runs only with the TensorRT version and the GPU type that built it. | plan file |
| host | The computer that runs the model in fp32. | server, reference machine |
| host run | The fp32 run of the model on the host. | golden run, baseline run |
| reference | The record of a host run: the accuracy after each iteration, the iteration at which each input halts, and the hidden state after iteration 2. | golden, ground truth |
| device run | A run of a build on its device. | on-device inference, deployment run |
| cosine | The cosine similarity between the hidden state of a build and the hidden state of the reference, as a mean for all inputs. | phi, similarity score |
| threshold | The cosine below which a build fails the check. Each toolchain has one threshold. | cut, floor, gate value |
| check | The comparison of the cosine after iteration 2 with the threshold. "Check" is a noun. Write "do the check". | gate, probe, test (for this comparison) |
| answer | The output of the model for one input: the argmax of `logits` on the classes axis. The correct answers of the inputs are in the file of `--answers`. A position with a negative correct answer is not scored. | label (for this meaning), target, ground truth |
| output agreement | The share of answer positions where the answer of a build equals the answer of the reference after iteration 2. With the correct answers, a position with a negative correct answer is not counted. It is a second signal beside the cosine. | agreement rate, prediction agreement |
| calibration | The procedure that sets the threshold of a toolchain: the lowest cosine of the builds that are correct from their accuracy. It also sets the output agreement threshold: the lowest output agreement of these builds. The command is `firstlight calibrate`. | tuning, fitting |
| verdict | The result of the check: `pass` or `fail`. | decision, outcome |
| label | The known condition of a build from its accuracy: `correct`, `degraded`, or `broken`. A correct build has an accuracy of 95% or more of the accuracy of the host. A broken build has less than 50%. | PASS, WARN, FAIL (as labels) |
| repair | Iterations at a higher precision that run after the run of a build that failed the check. | finish, polish |
| halting iteration | The iteration at which the model stops an input. | exit, exit depth, stop step |
| energy per iteration | The energy that a device uses for one iteration, in joules. | step energy, e_d |
| record | One line of JSON that holds the data of one run. | row, log entry, result |
| benchmark | The released records and hidden states of the builds. | corpus, dataset (in prose) |
| detector | A function that gives a score to a build from its hidden states or outputs. The benchmark gives the misses and the false alarms of a detector. | classifier, method |

The research scripts use other words. `step`, `stepc`, and `loop` mean iteration. `carry`, `zH`, and `zL` mean hidden state. `gate` and `probe` mean check. `phi` means cosine. `PASS`, `WARN`, and `FAIL` mean correct, degraded, and broken.
