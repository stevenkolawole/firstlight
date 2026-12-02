# Why a negated DEQ build passed the check

**Question.** An outside agent wrapped a small deep equilibrium model (DEQ, Bai et al. 2019: the state is iterated
as z ← tanh(W z + U x + b) until it stops changing) and built a copy with W negated. The check passed it at
-t 0.9 with cosine 0.9872. Does that mean the iteration-2 check misses a broken DEQ build?

## In short

- No broken DEQ build passes. Across 280 simulated builds of 20 toy DEQs and 14 builds of a trained one, every
  broken build fails both the phone threshold (0.8207) and the GPU threshold (0.8557). Measured.
- The negated build is not broken. It keeps 84.5% and 89.5% of the fp32 answers on the two outsider toys, so by the
  paper's labels it is degraded, and the paper's claim leaves degraded builds out. Measured.
- The toy barely uses its loop. Its recurrent weights W have spectral norm 0.31 and 0.36, not the 0.8 and 0.95 its
  script intended (it divided by the Frobenius norm), so W z is 7% to 14% the size of the input term U x + b.
  Zeroing W outright keeps 92% to 95% of the answers. Measured.
- When the loop matters, the negated build fails. On a DEQ trained on a task where zeroing W costs 14.5 accuracy
  points, the negated build reads cosine 0.39 at iteration 2 and solves 55.8% against 90.8% for fp32. Measured.
- A later check state does not help. In a contractive DEQ the cosine at iteration 2 equals the cosine at the fixed
  point to two decimals, so a fault shows fully at iteration 2 and does not grow. Measured.
- Recommendation: no change to the check. Add one limit to the README saying the check separates broken builds
  from correct ones and does not grade degraded builds. Proposed.

## Setup

Builds are simulated in PyTorch on the CPU: each build is the fp32 model with one fault in its weights, and no
toolchain is involved. `deq_check.py` in this folder runs everything in about 6 minutes on 4 threads.

- **Toys.** The outsider's two models, rebuilt from its script with the same seeds, and 18 more with W scaled to a
  true spectral norm of 0.95, 1.5 or 3.0, input weights U at 0.2 or 0.5, three seeds each. Width 24, input 12,
  5 classes from a fixed random head. 1,000 random inputs.
- **Trained DEQ.** Width 24, trained for 4 minutes through 20 unrolled iterations from z = 0 to imitate a teacher
  DEQ whose W has spectral norm 0.95 (20,000 training inputs, 2,000 test inputs).
- **Faults.** W negated, U negated, W zeroed, U zeroed, all weights fake-quantized to int8 and to int4 (symmetric,
  per tensor), and random noise added to W or U at 0.1, 0.3, 1 and 2 times the weight's own norm.
- **Signals.** The check's cosine (`firstlight.check.cosine`, mean over inputs) at every iteration up to 20 and
  at iteration 500, and the share of answers that match fp32.
- **Labels.** The paper's labels (`label()` in the script), fixed before looking: correct at 95% or more of fp32's performance, broken
  below 50%, degraded in between. Performance is task accuracy for the trained DEQ. The toys have no task, so
  performance is the share of answers that match fp32.

## Results

The negated build of the outsider toy passes because the fault barely changes the model. W enters only through
W z, and z starts at zero, so iteration 1 does not see W at all. From iteration 2 on, W z is 7% (the 0.9872 run)
to 14% (the 0.9617 run) the size of U x + b, so flipping its sign moves the state little. Measured: cosine 0.9585
and 0.9848 at iteration 2 on 1,000 inputs, against 0.9617 and 0.9872 on the outsider's 10.

The check's verdicts match the labels on broken builds in every model tested. Across the 20 toys, the 28 broken
builds of the contractive toys (spectral norm below 1) read at most 0.663, the 26 broken builds at spectral
norm 1.5 at most 0.750, and the 41 at spectral norm 3.0 at most 0.810, all below 0.8207. Every correct build reads
0.996 or more. Measured.

Degraded builds often pass: 54 of 63 in the contractive toys, 2 of 6 in the trained DEQ. Measured. Training stops on a 240 s clock, so the trained DEQ differs between runs. The numbers above are from one run;
a second run of the same script gave 3 correct, 7 degraded and 4 broken builds, broken builds at most 0.522 and all
failing, and 3 of 7 degraded builds passing. Measured. The thresholds
are the lowest cosine of a correct build on the paper's models, so a degraded build that stays above them passes by
design.

The trained DEQ uses its loop: its W has spectral norm 3.69 and W z is 61% the size of the input term. It does
not reach a fixed point (the state still moves by 4.8 per step at iteration 500), but its answers settle: accuracy
is 90.8% at iterations 20 and 500 alike. Measured.

The cosine after iteration 2 does not separate better later. In the contractive toys the ranges of the cosine at
iterations 2, 20 and 500 differ by at most 0.003 for every label. In the trained DEQ, later states spread
a little: the gap between the lowest correct build and the highest degraded one is 0.009 at iteration 2 and 0.030
at iteration 20. Inferred from the same table: a fault in a contractive loop shifts the fixed point once and the
contraction holds the error there, so nothing accumulates after iteration 2.

Output agreement at iteration 2 also separates broken from correct here (broken at most 0.627, correct at least
0.891), so it gives no reason to switch signals. Measured.

| Model | Build | Cosine at iteration 2 | Cosine at iteration 20 | Cosine at iteration 500 | Answers | Label | Phone threshold |
|---|---|---|---|---|---|---|---|
| Outsider toy (the 0.9617 run) | negate W | 0.9585 | 0.9587 | 0.9587 | 84.5% match fp32 | degraded | pass |
| Outsider toy (the 0.9617 run) | zero W | 0.9899 | 0.9894 | 0.9894 | 91.7% match fp32 | degraded | pass |
| Outsider toy (the 0.9617 run) | int8 fake-quantized | 1.0000 | 1.0000 | 1.0000 | 99.0% match fp32 | correct | pass |
| Outsider toy (the 0.9617 run) | int4 fake-quantized | 0.9923 | 0.9923 | 0.9923 | 88.5% match fp32 | degraded | pass |
| Outsider toy (the 0.9617 run) | W plus noise of size 1.0 | 0.9897 | 0.9894 | 0.9894 | 92.5% match fp32 | degraded | pass |
| Outsider toy (the 0.9617 run) | W plus noise of size 2.0 | 0.9598 | 0.9566 | 0.9566 | 85.9% match fp32 | degraded | pass |
| Outsider toy (the 0.9617 run) | negate U | -0.9228 | -0.9226 | -0.9226 | 0.2% match fp32 | broken | fail |
| Outsider toy (the 0.9872 run) | negate W | 0.9848 | 0.9848 | 0.9848 | 89.5% match fp32 | degraded | pass |
| Outsider toy (the 0.9872 run) | zero W | 0.9962 | 0.9962 | 0.9962 | 94.9% match fp32 | degraded | pass |
| Outsider toy (the 0.9872 run) | int8 fake-quantized | 1.0000 | 1.0000 | 1.0000 | 99.6% match fp32 | correct | pass |
| Outsider toy (the 0.9872 run) | int4 fake-quantized | 0.9894 | 0.9894 | 0.9894 | 87.4% match fp32 | degraded | pass |
| Outsider toy (the 0.9872 run) | W plus noise of size 1.0 | 0.9962 | 0.9961 | 0.9961 | 95.1% match fp32 | correct | pass |
| Outsider toy (the 0.9872 run) | W plus noise of size 2.0 | 0.9848 | 0.9845 | 0.9845 | 89.5% match fp32 | degraded | pass |
| Outsider toy (the 0.9872 run) | negate U | -0.9826 | -0.9826 | -0.9826 | 0.0% match fp32 | broken | fail |
| Toy, W spectral norm 0.95 | negate W | 0.8784 | 0.8842 | 0.8842 | 67.3% match fp32 | degraded | pass |
| Toy, W spectral norm 0.95 | zero W | 0.9657 | 0.9662 | 0.9662 | 82.2% match fp32 | degraded | pass |
| Toy, W spectral norm 0.95 | int8 fake-quantized | 1.0000 | 1.0000 | 1.0000 | 99.3% match fp32 | correct | pass |
| Toy, W spectral norm 0.95 | int4 fake-quantized | 0.9856 | 0.9856 | 0.9856 | 89.2% match fp32 | degraded | pass |
| Toy, W spectral norm 0.95 | W plus noise of size 1.0 | 0.9668 | 0.9559 | 0.9559 | 85.4% match fp32 | degraded | pass |
| Toy, W spectral norm 0.95 | W plus noise of size 2.0 | 0.8851 | 0.8409 | 0.8405 | 70.0% match fp32 | degraded | pass |
| Toy, W spectral norm 0.95 | negate U | -0.9866 | -0.9854 | -0.9854 | 0.0% match fp32 | broken | fail |
| Trained DEQ | negate W | 0.3901 | 0.5183 | 0.5209 | 55.8% accuracy (fp32 90.8%) | degraded | fail |
| Trained DEQ | zero W | 0.7532 | 0.8227 | 0.8241 | 76.3% accuracy (fp32 90.8%) | degraded | fail |
| Trained DEQ | int8 fake-quantized | 0.9999 | 0.9998 | 0.9798 | 90.5% accuracy (fp32 90.8%) | correct | pass |
| Trained DEQ | int4 fake-quantized | 0.9742 | 0.9506 | 0.9415 | 86.9% accuracy (fp32 90.8%) | correct | pass |
| Trained DEQ | W plus noise of size 1.0 | 0.7617 | 0.6681 | 0.6621 | 61.9% accuracy (fp32 90.8%) | degraded | fail |
| Trained DEQ | W plus noise of size 2.0 | 0.5233 | 0.3998 | 0.3956 | 44.7% accuracy (fp32 90.8%) | broken | fail |
| Trained DEQ | negate U | -0.8444 | -0.8403 | -0.8390 | 0.1% accuracy (fp32 90.8%) | broken | fail |

Answers are the share matching fp32 after 20 iterations for the toys, and test accuracy after 20 iterations for
the trained DEQ. "Toy, W spectral norm 0.95" is seed 1 with U at 0.5; the other seeds are in the appendix.

## Proposed limit for the README

"The check separates broken builds from correct ones. A degraded build, which keeps between half and 95% of the
host's accuracy, can pass; in a model whose recurrent weights are small next to its input weights, even a build
with those weights negated is degraded rather than broken."

A wrapping test with a deliberately broken build should first confirm the fault breaks the fp32 model: run the
faulty model on the host and check its accuracy, before reading the check's verdict.

## Evidence appendix

Run: `OMP_NUM_THREADS=4 nice -n 15 python plan/experiments/deq_check.py --out <file>`; 85,487 training steps,
last loss 0.0769; teacher class counts on the training set 3529, 5667, 4452, 3817, 2535.

Size of W against the input term (‖W z1‖ / ‖U x + b‖ in the update that makes z2, mean over inputs) and the
fixed-point residual (largest step at iteration 500):

```
outsider deq2 (0.9617 run)   spectral norm W 0.364  share 0.14  residual 1.1e-07
outsider deq  (0.9872 run)   spectral norm W 0.307  share 0.07  residual 8.6e-08
spectral 0.95 U*0.5 seed 1   spectral norm W 0.950  share 0.21  residual 2.4e-07
trained                      spectral norm W 3.689  share 0.61  residual 4.8e+00
```

Ranges by label (cosine at iterations 2, 20, 500; agreement at iteration 2; passes at the phone and GPU thresholds):

```
toys, spectral norm <1
  correct   n= 21 cos2 [0.996, 1.000] cos20 [0.996, 1.000] cos500 [0.996, 1.000] agree2 [0.953, 0.999] pass phone 21 gpu 21
  degraded  n= 63 cos2 [0.601, 0.997] cos20 [0.601, 0.997] cos500 [0.601, 0.997] agree2 [0.516, 0.953] pass phone 54 gpu 53
  broken    n= 28 cos2 [-0.988, 0.663] cos20 [-0.988, 0.660] cos500 [-0.988, 0.660] agree2 [0.000, 0.497] pass phone 0 gpu 0
toys, spectral norm 1.5
  correct   n= 12 cos2 [0.999, 1.000] cos20 [0.996, 1.000] cos500 [0.995, 1.000] agree2 [0.963, 0.997] pass phone 12 gpu 12
  degraded  n= 46 cos2 [0.614, 0.995] cos20 [0.605, 0.994] cos500 [0.605, 0.994] agree2 [0.498, 0.939] pass phone 37 gpu 34
  broken    n= 26 cos2 [-0.988, 0.750] cos20 [-0.988, 0.603] cos500 [-0.988, 0.603] agree2 [0.000, 0.577] pass phone 0 gpu 0
toys, spectral norm 3.0
  correct   n=  6 cos2 [1.000, 1.000] cos20 [0.998, 1.000] cos500 [0.913, 0.999] agree2 [0.989, 0.997] pass phone 6 gpu 6
  degraded  n= 37 cos2 [0.634, 0.998] cos20 [0.523, 0.989] cos500 [0.506, 0.988] agree2 [0.513, 0.958] pass phone 31 gpu 30
  broken    n= 41 cos2 [-0.988, 0.810] cos20 [-0.977, 0.642] cos500 [-0.977, 0.635] agree2 [0.000, 0.627] pass phone 0 gpu 0
trained
  correct   n=  4 cos2 [0.974, 1.000] cos20 [0.951, 1.000] cos500 [0.942, 0.980] agree2 [0.891, 0.993] pass phone 4 gpu 4
  degraded  n=  6 cos2 [0.390, 0.965] cos20 [0.518, 0.921] cos500 [0.521, 0.919] agree2 [0.490, 0.906] pass phone 2 gpu 2
  broken    n=  4 cos2 [-0.844, 0.523] cos20 [-0.840, 0.400] cos500 [-0.839, 0.396] agree2 [0.001, 0.604] pass phone 0 gpu 0

All builds: model | build | cos it1 | it2 | it20 | it500 | agree it20 (toys) or accuracy it20 (trained)
outsider deq2 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
outsider deq2 | negate W | 1.0000 | 0.9585 | 0.9587 | 0.9587 | 0.845
outsider deq2 | negate U | -0.9198 | -0.9228 | -0.9226 | -0.9226 | 0.002
outsider deq2 | zero W | 1.0000 | 0.9899 | 0.9894 | 0.9894 | 0.917
outsider deq2 | zero U | 0.1942 | 0.1854 | 0.1854 | 0.1854 | 0.330
outsider deq2 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.990
outsider deq2 | int4 all weights | 0.9923 | 0.9923 | 0.9923 | 0.9923 | 0.885
outsider deq2 | noise W x0.1 | 1.0000 | 0.9999 | 0.9999 | 0.9999 | 0.993
outsider deq2 | noise W x0.3 | 1.0000 | 0.9991 | 0.9991 | 0.9991 | 0.973
outsider deq2 | noise W x1.0 | 1.0000 | 0.9897 | 0.9894 | 0.9894 | 0.925
outsider deq2 | noise W x2.0 | 1.0000 | 0.9598 | 0.9566 | 0.9566 | 0.859
outsider deq2 | noise U x0.1 | 0.9946 | 0.9946 | 0.9945 | 0.9945 | 0.946
outsider deq2 | noise U x0.3 | 0.9534 | 0.9526 | 0.9524 | 0.9524 | 0.839
outsider deq2 | noise U x1.0 | 0.6657 | 0.6603 | 0.6598 | 0.6598 | 0.559
outsider deq2 | noise U x2.0 | 0.3791 | 0.3732 | 0.3732 | 0.3732 | 0.424
outsider deq | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
outsider deq | negate W | 1.0000 | 0.9848 | 0.9848 | 0.9848 | 0.895
outsider deq | negate U | -0.9824 | -0.9826 | -0.9826 | -0.9826 | 0.000
outsider deq | zero W | 1.0000 | 0.9962 | 0.9962 | 0.9962 | 0.949
outsider deq | zero U | 0.0854 | 0.0815 | 0.0813 | 0.0813 | 0.266
outsider deq | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.996
outsider deq | int4 all weights | 0.9893 | 0.9894 | 0.9894 | 0.9894 | 0.874
outsider deq | noise W x0.1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.999
outsider deq | noise W x0.3 | 1.0000 | 0.9997 | 0.9997 | 0.9997 | 0.991
outsider deq | noise W x1.0 | 1.0000 | 0.9962 | 0.9961 | 0.9961 | 0.951
outsider deq | noise W x2.0 | 1.0000 | 0.9848 | 0.9845 | 0.9845 | 0.895
outsider deq | noise U x0.1 | 0.9925 | 0.9924 | 0.9924 | 0.9924 | 0.938
outsider deq | noise U x0.3 | 0.9368 | 0.9359 | 0.9358 | 0.9358 | 0.792
outsider deq | noise U x1.0 | 0.6033 | 0.6009 | 0.6007 | 0.6007 | 0.532
outsider deq | noise U x2.0 | 0.3245 | 0.3232 | 0.3232 | 0.3232 | 0.370
spectral 0.95 U*0.2 seed 1 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 0.95 U*0.2 seed 1 | negate W | 1.0000 | 0.7660 | 0.7789 | 0.7789 | 0.524
spectral 0.95 U*0.2 seed 1 | negate U | -0.9462 | -0.9407 | -0.9251 | -0.9251 | 0.001
spectral 0.95 U*0.2 seed 1 | zero W | 1.0000 | 0.9347 | 0.9298 | 0.9298 | 0.735
spectral 0.95 U*0.2 seed 1 | zero U | 0.1437 | 0.1426 | 0.1486 | 0.1486 | 0.316
spectral 0.95 U*0.2 seed 1 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.997
spectral 0.95 U*0.2 seed 1 | int4 all weights | 0.9912 | 0.9886 | 0.9885 | 0.9885 | 0.903
spectral 0.95 U*0.2 seed 1 | noise W x0.1 | 1.0000 | 0.9994 | 0.9990 | 0.9990 | 0.978
spectral 0.95 U*0.2 seed 1 | noise W x0.3 | 1.0000 | 0.9942 | 0.9907 | 0.9907 | 0.926
spectral 0.95 U*0.2 seed 1 | noise W x1.0 | 1.0000 | 0.9410 | 0.8828 | 0.8826 | 0.751
spectral 0.95 U*0.2 seed 1 | noise W x2.0 | 1.0000 | 0.8105 | 0.6291 | 0.6237 | 0.521
spectral 0.95 U*0.2 seed 1 | noise U x0.1 | 0.9943 | 0.9937 | 0.9933 | 0.9933 | 0.932
spectral 0.95 U*0.2 seed 1 | noise U x0.3 | 0.9523 | 0.9472 | 0.9450 | 0.9450 | 0.793
spectral 0.95 U*0.2 seed 1 | noise U x1.0 | 0.6854 | 0.6660 | 0.6655 | 0.6655 | 0.511
spectral 0.95 U*0.2 seed 1 | noise U x2.0 | 0.4212 | 0.4047 | 0.4086 | 0.4086 | 0.353
spectral 0.95 U*0.2 seed 2 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 0.95 U*0.2 seed 2 | negate W | 1.0000 | 0.7492 | 0.7605 | 0.7605 | 0.563
spectral 0.95 U*0.2 seed 2 | negate U | -0.9325 | -0.9495 | -0.9471 | -0.9471 | 0.000
spectral 0.95 U*0.2 seed 2 | zero W | 1.0000 | 0.9336 | 0.9317 | 0.9317 | 0.781
spectral 0.95 U*0.2 seed 2 | zero U | 0.1660 | 0.1332 | 0.1445 | 0.1445 | 0.201
spectral 0.95 U*0.2 seed 2 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.989
spectral 0.95 U*0.2 seed 2 | int4 all weights | 0.9896 | 0.9886 | 0.9883 | 0.9883 | 0.869
spectral 0.95 U*0.2 seed 2 | noise W x0.1 | 1.0000 | 0.9994 | 0.9993 | 0.9993 | 0.981
spectral 0.95 U*0.2 seed 2 | noise W x0.3 | 1.0000 | 0.9945 | 0.9938 | 0.9938 | 0.943
spectral 0.95 U*0.2 seed 2 | noise W x1.0 | 1.0000 | 0.9422 | 0.9301 | 0.9301 | 0.775
spectral 0.95 U*0.2 seed 2 | noise W x2.0 | 1.0000 | 0.8110 | 0.6958 | 0.6908 | 0.529
spectral 0.95 U*0.2 seed 2 | noise U x0.1 | 0.9948 | 0.9946 | 0.9946 | 0.9946 | 0.932
spectral 0.95 U*0.2 seed 2 | noise U x0.3 | 0.9539 | 0.9531 | 0.9521 | 0.9521 | 0.811
spectral 0.95 U*0.2 seed 2 | noise U x1.0 | 0.6591 | 0.6633 | 0.6600 | 0.6600 | 0.498
spectral 0.95 U*0.2 seed 2 | noise U x2.0 | 0.3638 | 0.3784 | 0.3760 | 0.3760 | 0.347
spectral 0.95 U*0.2 seed 3 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 0.95 U*0.2 seed 3 | negate W | 1.0000 | 0.7982 | 0.8053 | 0.8053 | 0.643
spectral 0.95 U*0.2 seed 3 | negate U | -0.9491 | -0.9475 | -0.9493 | -0.9493 | 0.001
spectral 0.95 U*0.2 seed 3 | zero W | 1.0000 | 0.9489 | 0.9416 | 0.9416 | 0.830
spectral 0.95 U*0.2 seed 3 | zero U | 0.1534 | 0.1551 | 0.1538 | 0.1538 | 0.249
spectral 0.95 U*0.2 seed 3 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.996
spectral 0.95 U*0.2 seed 3 | int4 all weights | 0.9889 | 0.9872 | 0.9866 | 0.9866 | 0.885
spectral 0.95 U*0.2 seed 3 | noise W x0.1 | 1.0000 | 0.9995 | 0.9993 | 0.9993 | 0.979
spectral 0.95 U*0.2 seed 3 | noise W x0.3 | 1.0000 | 0.9954 | 0.9935 | 0.9935 | 0.935
spectral 0.95 U*0.2 seed 3 | noise W x1.0 | 1.0000 | 0.9544 | 0.9244 | 0.9244 | 0.806
spectral 0.95 U*0.2 seed 3 | noise W x2.0 | 1.0000 | 0.8532 | 0.7248 | 0.7252 | 0.576
spectral 0.95 U*0.2 seed 3 | noise U x0.1 | 0.9946 | 0.9945 | 0.9945 | 0.9945 | 0.929
spectral 0.95 U*0.2 seed 3 | noise U x0.3 | 0.9536 | 0.9534 | 0.9531 | 0.9531 | 0.809
spectral 0.95 U*0.2 seed 3 | noise U x1.0 | 0.6727 | 0.6750 | 0.6691 | 0.6691 | 0.534
spectral 0.95 U*0.2 seed 3 | noise U x2.0 | 0.3909 | 0.3942 | 0.3858 | 0.3858 | 0.396
spectral 0.95 U*0.5 seed 1 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 0.95 U*0.5 seed 1 | negate W | 1.0000 | 0.8784 | 0.8842 | 0.8842 | 0.673
spectral 0.95 U*0.5 seed 1 | negate U | -0.9878 | -0.9866 | -0.9854 | -0.9854 | 0.000
spectral 0.95 U*0.5 seed 1 | zero W | 1.0000 | 0.9657 | 0.9662 | 0.9662 | 0.822
spectral 0.95 U*0.5 seed 1 | zero U | 0.0539 | 0.0488 | 0.0444 | 0.0444 | 0.233
spectral 0.95 U*0.5 seed 1 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.993
spectral 0.95 U*0.5 seed 1 | int4 all weights | 0.9877 | 0.9856 | 0.9856 | 0.9856 | 0.892
spectral 0.95 U*0.5 seed 1 | noise W x0.1 | 1.0000 | 0.9996 | 0.9996 | 0.9996 | 0.989
spectral 0.95 U*0.5 seed 1 | noise W x0.3 | 1.0000 | 0.9969 | 0.9961 | 0.9961 | 0.958
spectral 0.95 U*0.5 seed 1 | noise W x1.0 | 1.0000 | 0.9668 | 0.9559 | 0.9559 | 0.854
spectral 0.95 U*0.5 seed 1 | noise W x2.0 | 1.0000 | 0.8851 | 0.8409 | 0.8405 | 0.700
spectral 0.95 U*0.5 seed 1 | noise U x0.1 | 0.9918 | 0.9910 | 0.9909 | 0.9909 | 0.920
spectral 0.95 U*0.5 seed 1 | noise U x0.3 | 0.9339 | 0.9285 | 0.9278 | 0.9278 | 0.761
spectral 0.95 U*0.5 seed 1 | noise U x1.0 | 0.6272 | 0.6149 | 0.6143 | 0.6143 | 0.494
spectral 0.95 U*0.5 seed 1 | noise U x2.0 | 0.3722 | 0.3643 | 0.3652 | 0.3652 | 0.346
spectral 0.95 U*0.5 seed 2 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 0.95 U*0.5 seed 2 | negate W | 1.0000 | 0.8667 | 0.8725 | 0.8725 | 0.698
spectral 0.95 U*0.5 seed 2 | negate U | -0.9851 | -0.9875 | -0.9871 | -0.9871 | 0.000
spectral 0.95 U*0.5 seed 2 | zero W | 1.0000 | 0.9644 | 0.9649 | 0.9649 | 0.838
spectral 0.95 U*0.5 seed 2 | zero U | 0.0635 | 0.0470 | 0.0561 | 0.0561 | 0.175
spectral 0.95 U*0.5 seed 2 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.991
spectral 0.95 U*0.5 seed 2 | int4 all weights | 0.9857 | 0.9847 | 0.9847 | 0.9847 | 0.878
spectral 0.95 U*0.5 seed 2 | noise W x0.1 | 1.0000 | 0.9996 | 0.9996 | 0.9996 | 0.974
spectral 0.95 U*0.5 seed 2 | noise W x0.3 | 1.0000 | 0.9968 | 0.9968 | 0.9968 | 0.949
spectral 0.95 U*0.5 seed 2 | noise W x1.0 | 1.0000 | 0.9661 | 0.9652 | 0.9652 | 0.847
spectral 0.95 U*0.5 seed 2 | noise W x2.0 | 1.0000 | 0.8805 | 0.8709 | 0.8711 | 0.716
spectral 0.95 U*0.5 seed 2 | noise U x0.1 | 0.9930 | 0.9927 | 0.9927 | 0.9927 | 0.928
spectral 0.95 U*0.5 seed 2 | noise U x0.3 | 0.9392 | 0.9372 | 0.9367 | 0.9367 | 0.782
spectral 0.95 U*0.5 seed 2 | noise U x1.0 | 0.5993 | 0.5990 | 0.5986 | 0.5986 | 0.475
spectral 0.95 U*0.5 seed 2 | noise U x2.0 | 0.3188 | 0.3249 | 0.3246 | 0.3246 | 0.330
spectral 0.95 U*0.5 seed 3 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 0.95 U*0.5 seed 3 | negate W | 1.0000 | 0.8948 | 0.8992 | 0.8992 | 0.751
spectral 0.95 U*0.5 seed 3 | negate U | -0.9889 | -0.9882 | -0.9883 | -0.9883 | 0.000
spectral 0.95 U*0.5 seed 3 | zero W | 1.0000 | 0.9730 | 0.9711 | 0.9711 | 0.874
spectral 0.95 U*0.5 seed 3 | zero U | 0.0662 | 0.0653 | 0.0665 | 0.0665 | 0.233
spectral 0.95 U*0.5 seed 3 | int8 all weights | 1.0000 | 1.0000 | 0.9999 | 0.9999 | 0.994
spectral 0.95 U*0.5 seed 3 | int4 all weights | 0.9848 | 0.9831 | 0.9828 | 0.9828 | 0.869
spectral 0.95 U*0.5 seed 3 | noise W x0.1 | 1.0000 | 0.9997 | 0.9997 | 0.9997 | 0.989
spectral 0.95 U*0.5 seed 3 | noise W x0.3 | 1.0000 | 0.9975 | 0.9970 | 0.9970 | 0.966
spectral 0.95 U*0.5 seed 3 | noise W x1.0 | 1.0000 | 0.9738 | 0.9672 | 0.9672 | 0.871
spectral 0.95 U*0.5 seed 3 | noise W x2.0 | 1.0000 | 0.9088 | 0.8792 | 0.8789 | 0.717
spectral 0.95 U*0.5 seed 3 | noise U x0.1 | 0.9925 | 0.9922 | 0.9921 | 0.9921 | 0.923
spectral 0.95 U*0.5 seed 3 | noise U x0.3 | 0.9376 | 0.9365 | 0.9359 | 0.9359 | 0.777
spectral 0.95 U*0.5 seed 3 | noise U x1.0 | 0.6184 | 0.6169 | 0.6140 | 0.6140 | 0.490
spectral 0.95 U*0.5 seed 3 | noise U x2.0 | 0.3487 | 0.3491 | 0.3462 | 0.3462 | 0.383
spectral 1.5 U*0.2 seed 1 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 1.5 U*0.2 seed 1 | negate W | 1.0000 | 0.5109 | 0.5599 | 0.5602 | 0.379
spectral 1.5 U*0.2 seed 1 | negate U | -0.9462 | -0.9378 | -0.8863 | -0.8864 | 0.001
spectral 1.5 U*0.2 seed 1 | zero W | 1.0000 | 0.8525 | 0.8148 | 0.8147 | 0.613
spectral 1.5 U*0.2 seed 1 | zero U | 0.1437 | 0.1409 | 0.1481 | 0.1482 | 0.370
spectral 1.5 U*0.2 seed 1 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.995
spectral 1.5 U*0.2 seed 1 | int4 all weights | 0.9912 | 0.9861 | 0.9840 | 0.9839 | 0.903
spectral 1.5 U*0.2 seed 1 | noise W x0.1 | 1.0000 | 0.9986 | 0.9955 | 0.9954 | 0.957
spectral 1.5 U*0.2 seed 1 | noise W x0.3 | 1.0000 | 0.9873 | 0.9582 | 0.9575 | 0.872
spectral 1.5 U*0.2 seed 1 | noise W x1.0 | 1.0000 | 0.8810 | 0.6844 | 0.6794 | 0.557
spectral 1.5 U*0.2 seed 1 | noise W x2.0 | 1.0000 | 0.6771 | 0.3717 | 0.3605 | 0.341
spectral 1.5 U*0.2 seed 1 | noise U x0.1 | 0.9943 | 0.9933 | 0.9903 | 0.9903 | 0.933
spectral 1.5 U*0.2 seed 1 | noise U x0.3 | 0.9523 | 0.9442 | 0.9290 | 0.9290 | 0.794
spectral 1.5 U*0.2 seed 1 | noise U x1.0 | 0.6854 | 0.6545 | 0.6439 | 0.6439 | 0.528
spectral 1.5 U*0.2 seed 1 | noise U x2.0 | 0.4212 | 0.3928 | 0.4027 | 0.4027 | 0.388
spectral 1.5 U*0.2 seed 2 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 1.5 U*0.2 seed 2 | negate W | 1.0000 | 0.4757 | 0.5249 | 0.5249 | 0.383
spectral 1.5 U*0.2 seed 2 | negate U | -0.9325 | -0.9554 | -0.9501 | -0.9501 | 0.000
spectral 1.5 U*0.2 seed 2 | zero W | 1.0000 | 0.8526 | 0.8377 | 0.8377 | 0.675
spectral 1.5 U*0.2 seed 2 | zero U | 0.1660 | 0.1192 | 0.1428 | 0.1428 | 0.232
spectral 1.5 U*0.2 seed 2 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.991
spectral 1.5 U*0.2 seed 2 | int4 all weights | 0.9896 | 0.9873 | 0.9848 | 0.9848 | 0.857
spectral 1.5 U*0.2 seed 2 | noise W x0.1 | 1.0000 | 0.9987 | 0.9980 | 0.9980 | 0.965
spectral 1.5 U*0.2 seed 2 | noise W x0.3 | 1.0000 | 0.9880 | 0.9821 | 0.9821 | 0.887
spectral 1.5 U*0.2 seed 2 | noise W x1.0 | 1.0000 | 0.8854 | 0.7958 | 0.7883 | 0.607
spectral 1.5 U*0.2 seed 2 | noise W x2.0 | 1.0000 | 0.6853 | 0.3898 | 0.3808 | 0.344
spectral 1.5 U*0.2 seed 2 | noise U x0.1 | 0.9948 | 0.9945 | 0.9941 | 0.9941 | 0.924
spectral 1.5 U*0.2 seed 2 | noise U x0.3 | 0.9539 | 0.9522 | 0.9483 | 0.9483 | 0.796
spectral 1.5 U*0.2 seed 2 | noise U x1.0 | 0.6591 | 0.6618 | 0.6513 | 0.6513 | 0.521
spectral 1.5 U*0.2 seed 2 | noise U x2.0 | 0.3638 | 0.3813 | 0.3756 | 0.3756 | 0.366
spectral 1.5 U*0.2 seed 3 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 1.5 U*0.2 seed 3 | negate W | 1.0000 | 0.5660 | 0.5975 | 0.5983 | 0.483
spectral 1.5 U*0.2 seed 3 | negate U | -0.9491 | -0.9466 | -0.9496 | -0.9496 | 0.000
spectral 1.5 U*0.2 seed 3 | zero W | 1.0000 | 0.8861 | 0.8478 | 0.8477 | 0.728
spectral 1.5 U*0.2 seed 3 | zero U | 0.1534 | 0.1560 | 0.1239 | 0.1203 | 0.234
spectral 1.5 U*0.2 seed 3 | int8 all weights | 1.0000 | 1.0000 | 0.9999 | 0.9999 | 0.991
spectral 1.5 U*0.2 seed 3 | int4 all weights | 0.9889 | 0.9856 | 0.9811 | 0.9810 | 0.870
spectral 1.5 U*0.2 seed 3 | noise W x0.1 | 1.0000 | 0.9989 | 0.9977 | 0.9977 | 0.959
spectral 1.5 U*0.2 seed 3 | noise W x0.3 | 1.0000 | 0.9901 | 0.9787 | 0.9787 | 0.881
spectral 1.5 U*0.2 seed 3 | noise W x1.0 | 1.0000 | 0.9096 | 0.7702 | 0.7692 | 0.620
spectral 1.5 U*0.2 seed 3 | noise W x2.0 | 1.0000 | 0.7496 | 0.4749 | 0.4515 | 0.421
spectral 1.5 U*0.2 seed 3 | noise U x0.1 | 0.9946 | 0.9944 | 0.9941 | 0.9941 | 0.926
spectral 1.5 U*0.2 seed 3 | noise U x0.3 | 0.9536 | 0.9523 | 0.9493 | 0.9493 | 0.798
spectral 1.5 U*0.2 seed 3 | noise U x1.0 | 0.6727 | 0.6725 | 0.6511 | 0.6510 | 0.509
spectral 1.5 U*0.2 seed 3 | noise U x2.0 | 0.3909 | 0.3924 | 0.3649 | 0.3649 | 0.366
spectral 1.5 U*0.5 seed 1 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 1.5 U*0.5 seed 1 | negate W | 1.0000 | 0.7366 | 0.7612 | 0.7612 | 0.546
spectral 1.5 U*0.5 seed 1 | negate U | -0.9878 | -0.9858 | -0.9817 | -0.9817 | 0.000
spectral 1.5 U*0.5 seed 1 | zero W | 1.0000 | 0.9189 | 0.9188 | 0.9188 | 0.728
spectral 1.5 U*0.5 seed 1 | zero U | 0.0539 | 0.0457 | 0.0372 | 0.0373 | 0.276
spectral 1.5 U*0.5 seed 1 | int8 all weights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.995
spectral 1.5 U*0.5 seed 1 | int4 all weights | 0.9877 | 0.9835 | 0.9828 | 0.9828 | 0.882
spectral 1.5 U*0.5 seed 1 | noise W x0.1 | 1.0000 | 0.9992 | 0.9987 | 0.9987 | 0.968
spectral 1.5 U*0.5 seed 1 | noise W x0.3 | 1.0000 | 0.9925 | 0.9878 | 0.9878 | 0.922
spectral 1.5 U*0.5 seed 1 | noise W x1.0 | 1.0000 | 0.9258 | 0.8769 | 0.8758 | 0.728
spectral 1.5 U*0.5 seed 1 | noise W x2.0 | 1.0000 | 0.7766 | 0.6688 | 0.6663 | 0.528
spectral 1.5 U*0.5 seed 1 | noise U x0.1 | 0.9918 | 0.9904 | 0.9895 | 0.9895 | 0.918
spectral 1.5 U*0.5 seed 1 | noise U x0.3 | 0.9339 | 0.9243 | 0.9214 | 0.9214 | 0.767
spectral 1.5 U*0.5 seed 1 | noise U x1.0 | 0.6272 | 0.6042 | 0.6026 | 0.6026 | 0.495
spectral 1.5 U*0.5 seed 1 | noise U x2.0 | 0.3722 | 0.3561 | 0.3586 | 0.3586 | 0.349
spectral 1.5 U*0.5 seed 2 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 1.5 U*0.5 seed 2 | negate W | 1.0000 | 0.7100 | 0.7346 | 0.7346 | 0.574
spectral 1.5 U*0.5 seed 2 | negate U | -0.9851 | -0.9882 | -0.9873 | -0.9873 | 0.000
spectral 1.5 U*0.5 seed 2 | zero W | 1.0000 | 0.9171 | 0.9179 | 0.9179 | 0.759
spectral 1.5 U*0.5 seed 2 | zero U | 0.0635 | 0.0374 | 0.0560 | 0.0560 | 0.191
spectral 1.5 U*0.5 seed 2 | int8 all weights | 1.0000 | 1.0000 | 0.9999 | 0.9999 | 0.991
spectral 1.5 U*0.5 seed 2 | int4 all weights | 0.9857 | 0.9833 | 0.9826 | 0.9826 | 0.874
spectral 1.5 U*0.5 seed 2 | noise W x0.1 | 1.0000 | 0.9992 | 0.9990 | 0.9990 | 0.961
spectral 1.5 U*0.5 seed 2 | noise W x0.3 | 1.0000 | 0.9925 | 0.9913 | 0.9913 | 0.900
spectral 1.5 U*0.5 seed 2 | noise W x1.0 | 1.0000 | 0.9240 | 0.9114 | 0.9116 | 0.743
spectral 1.5 U*0.5 seed 2 | noise W x2.0 | 1.0000 | 0.7713 | 0.7015 | 0.6961 | 0.538
spectral 1.5 U*0.5 seed 2 | noise U x0.1 | 0.9930 | 0.9923 | 0.9920 | 0.9920 | 0.922
spectral 1.5 U*0.5 seed 2 | noise U x0.3 | 0.9392 | 0.9345 | 0.9324 | 0.9324 | 0.778
spectral 1.5 U*0.5 seed 2 | noise U x1.0 | 0.5993 | 0.5954 | 0.5942 | 0.5942 | 0.493
spectral 1.5 U*0.5 seed 2 | noise U x2.0 | 0.3188 | 0.3254 | 0.3250 | 0.3250 | 0.339
spectral 1.5 U*0.5 seed 3 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 1.5 U*0.5 seed 3 | negate W | 1.0000 | 0.7660 | 0.7849 | 0.7849 | 0.623
spectral 1.5 U*0.5 seed 3 | negate U | -0.9889 | -0.9875 | -0.9875 | -0.9875 | 0.000
spectral 1.5 U*0.5 seed 3 | zero W | 1.0000 | 0.9368 | 0.9288 | 0.9288 | 0.795
spectral 1.5 U*0.5 seed 3 | zero U | 0.0662 | 0.0650 | 0.0534 | 0.0518 | 0.221
spectral 1.5 U*0.5 seed 3 | int8 all weights | 1.0000 | 0.9999 | 0.9999 | 0.9999 | 0.998
spectral 1.5 U*0.5 seed 3 | int4 all weights | 0.9848 | 0.9815 | 0.9801 | 0.9801 | 0.856
spectral 1.5 U*0.5 seed 3 | noise W x0.1 | 1.0000 | 0.9993 | 0.9990 | 0.9990 | 0.980
spectral 1.5 U*0.5 seed 3 | noise W x0.3 | 1.0000 | 0.9941 | 0.9914 | 0.9914 | 0.933
spectral 1.5 U*0.5 seed 3 | noise W x1.0 | 1.0000 | 0.9422 | 0.9128 | 0.9126 | 0.767
spectral 1.5 U*0.5 seed 3 | noise W x2.0 | 1.0000 | 0.8220 | 0.7346 | 0.7319 | 0.552
spectral 1.5 U*0.5 seed 3 | noise U x0.1 | 0.9925 | 0.9919 | 0.9915 | 0.9915 | 0.931
spectral 1.5 U*0.5 seed 3 | noise U x0.3 | 0.9376 | 0.9348 | 0.9321 | 0.9321 | 0.783
spectral 1.5 U*0.5 seed 3 | noise U x1.0 | 0.6184 | 0.6136 | 0.6054 | 0.6054 | 0.500
spectral 1.5 U*0.5 seed 3 | noise U x2.0 | 0.3487 | 0.3468 | 0.3391 | 0.3391 | 0.377
spectral 3.0 U*0.2 seed 1 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 3.0 U*0.2 seed 1 | negate W | 1.0000 | -0.0909 | 0.0713 | 0.0820 | 0.256
spectral 3.0 U*0.2 seed 1 | negate U | -0.9462 | -0.9309 | -0.7959 | -0.7875 | 0.012
spectral 3.0 U*0.2 seed 1 | zero W | 1.0000 | 0.6117 | 0.4908 | 0.4892 | 0.449
spectral 3.0 U*0.2 seed 1 | zero U | 0.1437 | 0.1384 | 0.0396 | 0.0565 | 0.321
spectral 3.0 U*0.2 seed 1 | int8 all weights | 1.0000 | 1.0000 | 0.9988 | 0.9833 | 0.980
spectral 3.0 U*0.2 seed 1 | int4 all weights | 0.9912 | 0.9797 | 0.9140 | 0.9018 | 0.828
spectral 3.0 U*0.2 seed 1 | noise W x0.1 | 1.0000 | 0.9964 | 0.9425 | 0.9256 | 0.897
spectral 3.0 U*0.2 seed 1 | noise W x0.3 | 1.0000 | 0.9686 | 0.8219 | 0.8126 | 0.712
spectral 3.0 U*0.2 seed 1 | noise W x1.0 | 1.0000 | 0.7531 | 0.3803 | 0.3900 | 0.317
spectral 3.0 U*0.2 seed 1 | noise W x2.0 | 1.0000 | 0.4822 | 0.1286 | 0.1330 | 0.215
spectral 3.0 U*0.2 seed 1 | noise U x0.1 | 0.9943 | 0.9925 | 0.9490 | 0.9296 | 0.910
spectral 3.0 U*0.2 seed 1 | noise U x0.3 | 0.9523 | 0.9384 | 0.8253 | 0.8107 | 0.765
spectral 3.0 U*0.2 seed 1 | noise U x1.0 | 0.6854 | 0.6340 | 0.5460 | 0.5440 | 0.527
spectral 3.0 U*0.2 seed 1 | noise U x2.0 | 0.4212 | 0.3710 | 0.3525 | 0.3491 | 0.397
spectral 3.0 U*0.2 seed 2 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 3.0 U*0.2 seed 2 | negate W | 1.0000 | -0.1525 | 0.0713 | 0.1086 | 0.161
spectral 3.0 U*0.2 seed 2 | negate U | -0.9325 | -0.9576 | -0.8363 | -0.7635 | 0.014
spectral 3.0 U*0.2 seed 2 | zero W | 1.0000 | 0.6225 | 0.5171 | 0.4920 | 0.414
spectral 3.0 U*0.2 seed 2 | zero U | 0.1660 | 0.1097 | 0.0881 | 0.0157 | 0.198
spectral 3.0 U*0.2 seed 2 | int8 all weights | 1.0000 | 0.9999 | 0.9990 | 0.9128 | 0.977
spectral 3.0 U*0.2 seed 2 | int4 all weights | 0.9896 | 0.9836 | 0.8734 | 0.7839 | 0.754
spectral 3.0 U*0.2 seed 2 | noise W x0.1 | 1.0000 | 0.9968 | 0.9374 | 0.8357 | 0.821
spectral 3.0 U*0.2 seed 2 | noise W x0.3 | 1.0000 | 0.9720 | 0.7501 | 0.7144 | 0.609
spectral 3.0 U*0.2 seed 2 | noise W x1.0 | 1.0000 | 0.7766 | 0.3246 | 0.2963 | 0.358
spectral 3.0 U*0.2 seed 2 | noise W x2.0 | 1.0000 | 0.5184 | 0.1199 | 0.1331 | 0.277
spectral 3.0 U*0.2 seed 2 | noise U x0.1 | 0.9948 | 0.9943 | 0.9631 | 0.8353 | 0.873
spectral 3.0 U*0.2 seed 2 | noise U x0.3 | 0.9539 | 0.9499 | 0.8358 | 0.7652 | 0.716
spectral 3.0 U*0.2 seed 2 | noise U x1.0 | 0.6591 | 0.6507 | 0.5235 | 0.5057 | 0.500
spectral 3.0 U*0.2 seed 2 | noise U x2.0 | 0.3638 | 0.3755 | 0.3048 | 0.2934 | 0.399
spectral 3.0 U*0.2 seed 3 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 3.0 U*0.2 seed 3 | negate W | 1.0000 | -0.0282 | -0.2158 | -0.2261 | 0.159
spectral 3.0 U*0.2 seed 3 | negate U | -0.9491 | -0.9451 | -0.8909 | -0.8836 | 0.007
spectral 3.0 U*0.2 seed 3 | zero W | 1.0000 | 0.6965 | 0.5146 | 0.5064 | 0.416
spectral 3.0 U*0.2 seed 3 | zero U | 0.1534 | 0.1552 | 0.1003 | 0.0979 | 0.292
spectral 3.0 U*0.2 seed 3 | int8 all weights | 1.0000 | 0.9999 | 0.9978 | 0.9880 | 0.986
spectral 3.0 U*0.2 seed 3 | int4 all weights | 0.9889 | 0.9812 | 0.8760 | 0.8648 | 0.757
spectral 3.0 U*0.2 seed 3 | noise W x0.1 | 1.0000 | 0.9970 | 0.9586 | 0.9383 | 0.857
spectral 3.0 U*0.2 seed 3 | noise W x0.3 | 1.0000 | 0.9750 | 0.8048 | 0.7819 | 0.628
spectral 3.0 U*0.2 seed 3 | noise W x1.0 | 1.0000 | 0.8103 | 0.2965 | 0.2758 | 0.274
spectral 3.0 U*0.2 seed 3 | noise W x2.0 | 1.0000 | 0.5884 | 0.2232 | 0.1690 | 0.223
spectral 3.0 U*0.2 seed 3 | noise U x0.1 | 0.9946 | 0.9937 | 0.9649 | 0.9451 | 0.904
spectral 3.0 U*0.2 seed 3 | noise U x0.3 | 0.9536 | 0.9475 | 0.8670 | 0.8517 | 0.734
spectral 3.0 U*0.2 seed 3 | noise U x1.0 | 0.6727 | 0.6565 | 0.5365 | 0.5316 | 0.379
spectral 3.0 U*0.2 seed 3 | noise U x2.0 | 0.3909 | 0.3779 | 0.2686 | 0.2626 | 0.273
spectral 3.0 U*0.5 seed 1 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 3.0 U*0.5 seed 1 | negate W | 1.0000 | 0.3237 | 0.4349 | 0.4349 | 0.359
spectral 3.0 U*0.5 seed 1 | negate U | -0.9878 | -0.9833 | -0.9464 | -0.9440 | 0.001
spectral 3.0 U*0.5 seed 1 | zero W | 1.0000 | 0.7508 | 0.7266 | 0.7250 | 0.541
spectral 3.0 U*0.5 seed 1 | zero U | 0.0539 | 0.0419 | 0.0051 | 0.0181 | 0.282
spectral 3.0 U*0.5 seed 1 | int8 all weights | 1.0000 | 0.9999 | 0.9996 | 0.9960 | 0.987
spectral 3.0 U*0.5 seed 1 | int4 all weights | 0.9877 | 0.9763 | 0.9478 | 0.9446 | 0.849
spectral 3.0 U*0.5 seed 1 | noise W x0.1 | 1.0000 | 0.9972 | 0.9811 | 0.9740 | 0.922
spectral 3.0 U*0.5 seed 1 | noise W x0.3 | 1.0000 | 0.9756 | 0.9035 | 0.8996 | 0.809
spectral 3.0 U*0.5 seed 1 | noise W x1.0 | 1.0000 | 0.8040 | 0.6110 | 0.6041 | 0.519
spectral 3.0 U*0.5 seed 1 | noise W x2.0 | 1.0000 | 0.5582 | 0.3470 | 0.3388 | 0.375
spectral 3.0 U*0.5 seed 1 | noise U x0.1 | 0.9918 | 0.9885 | 0.9711 | 0.9663 | 0.880
spectral 3.0 U*0.5 seed 1 | noise U x0.3 | 0.9339 | 0.9114 | 0.8650 | 0.8636 | 0.712
spectral 3.0 U*0.5 seed 1 | noise U x1.0 | 0.6272 | 0.5740 | 0.5540 | 0.5529 | 0.498
spectral 3.0 U*0.5 seed 1 | noise U x2.0 | 0.3722 | 0.3295 | 0.3378 | 0.3377 | 0.361
spectral 3.0 U*0.5 seed 2 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 3.0 U*0.5 seed 2 | negate W | 1.0000 | 0.2547 | 0.3786 | 0.3793 | 0.334
spectral 3.0 U*0.5 seed 2 | negate U | -0.9851 | -0.9879 | -0.9687 | -0.9629 | 0.002
spectral 3.0 U*0.5 seed 2 | zero W | 1.0000 | 0.7501 | 0.7348 | 0.7330 | 0.567
spectral 3.0 U*0.5 seed 2 | zero U | 0.0635 | 0.0263 | 0.0336 | -0.0028 | 0.255
spectral 3.0 U*0.5 seed 2 | int8 all weights | 1.0000 | 0.9999 | 0.9997 | 0.9931 | 0.985
spectral 3.0 U*0.5 seed 2 | int4 all weights | 0.9857 | 0.9782 | 0.9489 | 0.9414 | 0.816
spectral 3.0 U*0.5 seed 2 | noise W x0.1 | 1.0000 | 0.9973 | 0.9868 | 0.9806 | 0.910
spectral 3.0 U*0.5 seed 2 | noise W x0.3 | 1.0000 | 0.9762 | 0.9250 | 0.9223 | 0.773
spectral 3.0 U*0.5 seed 2 | noise W x1.0 | 1.0000 | 0.8075 | 0.6422 | 0.6353 | 0.486
spectral 3.0 U*0.5 seed 2 | noise W x2.0 | 1.0000 | 0.5666 | 0.3650 | 0.3666 | 0.339
spectral 3.0 U*0.5 seed 2 | noise U x0.1 | 0.9930 | 0.9910 | 0.9795 | 0.9695 | 0.908
spectral 3.0 U*0.5 seed 2 | noise U x0.3 | 0.9392 | 0.9255 | 0.8882 | 0.8845 | 0.746
spectral 3.0 U*0.5 seed 2 | noise U x1.0 | 0.5993 | 0.5771 | 0.5524 | 0.5515 | 0.477
spectral 3.0 U*0.5 seed 2 | noise U x2.0 | 0.3188 | 0.3190 | 0.3098 | 0.3093 | 0.365
spectral 3.0 U*0.5 seed 3 | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000
spectral 3.0 U*0.5 seed 3 | negate W | 1.0000 | 0.3662 | 0.4255 | 0.4233 | 0.375
spectral 3.0 U*0.5 seed 3 | negate U | -0.9889 | -0.9855 | -0.9772 | -0.9765 | 0.000
spectral 3.0 U*0.5 seed 3 | zero W | 1.0000 | 0.8050 | 0.7547 | 0.7533 | 0.615
spectral 3.0 U*0.5 seed 3 | zero U | 0.0662 | 0.0646 | 0.0410 | 0.0396 | 0.183
spectral 3.0 U*0.5 seed 3 | int8 all weights | 1.0000 | 0.9999 | 0.9998 | 0.9994 | 0.993
spectral 3.0 U*0.5 seed 3 | int4 all weights | 0.9848 | 0.9761 | 0.9451 | 0.9436 | 0.812
spectral 3.0 U*0.5 seed 3 | noise W x0.1 | 1.0000 | 0.9977 | 0.9892 | 0.9880 | 0.908
spectral 3.0 U*0.5 seed 3 | noise W x0.3 | 1.0000 | 0.9808 | 0.9342 | 0.9317 | 0.803
spectral 3.0 U*0.5 seed 3 | noise W x1.0 | 1.0000 | 0.8459 | 0.6620 | 0.6603 | 0.522
spectral 3.0 U*0.5 seed 3 | noise W x2.0 | 1.0000 | 0.6437 | 0.4174 | 0.4202 | 0.375
spectral 3.0 U*0.5 seed 3 | noise U x0.1 | 0.9925 | 0.9905 | 0.9774 | 0.9773 | 0.904
spectral 3.0 U*0.5 seed 3 | noise U x0.3 | 0.9376 | 0.9264 | 0.8904 | 0.8895 | 0.762
spectral 3.0 U*0.5 seed 3 | noise U x1.0 | 0.6184 | 0.5988 | 0.5542 | 0.5542 | 0.461
spectral 3.0 U*0.5 seed 3 | noise U x2.0 | 0.3487 | 0.3365 | 0.3021 | 0.3022 | 0.357
trained | fp32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.908
trained | negate W | 1.0000 | 0.3901 | 0.5183 | 0.5209 | 0.558
trained | negate U | -0.8432 | -0.8444 | -0.8403 | -0.8390 | 0.001
trained | zero W | 1.0000 | 0.7532 | 0.8227 | 0.8241 | 0.763
trained | zero U | 0.2191 | 0.1666 | 0.0675 | 0.0415 | 0.178
trained | int8 all weights | 1.0000 | 0.9999 | 0.9998 | 0.9798 | 0.905
trained | int4 all weights | 0.9871 | 0.9742 | 0.9506 | 0.9415 | 0.869
trained | noise W x0.1 | 1.0000 | 0.9959 | 0.9828 | 0.9643 | 0.908
trained | noise W x0.3 | 1.0000 | 0.9651 | 0.9214 | 0.9187 | 0.849
trained | noise W x1.0 | 1.0000 | 0.7617 | 0.6681 | 0.6621 | 0.619
trained | noise W x2.0 | 1.0000 | 0.5233 | 0.3998 | 0.3956 | 0.447
trained | noise U x0.1 | 0.9908 | 0.9888 | 0.9827 | 0.9614 | 0.890
trained | noise U x0.3 | 0.9261 | 0.9114 | 0.9054 | 0.8982 | 0.799
trained | noise U x1.0 | 0.5827 | 0.5282 | 0.5640 | 0.5639 | 0.498
trained | noise U x2.0 | 0.3092 | 0.2543 | 0.2874 | 0.2871 | 0.321
```
