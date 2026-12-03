# FirstLight

FirstLight checks whether a compiled build of a looped model is silently broken. It runs two
iterations of the build and compares the hidden state with the fp32 model's.

## Result

On the paper's records, the check caught 63 of 63 broken builds and flagged 0 of 52 correct builds.
`firstlight replay` prints these numbers. Evidence status: replayed from the records in
`firstlight/data/`.

## Command

```
firstlight replay
```

The command needs no device, no network and no GPU.

## Links

- Write-up: [Intelligence per Iteration: Auditing the Cost of Looped Models on Edge Devices](https://arxiv.org/abs/2611.39471)
- Companion work: [A Tilted Bowl Is Not a Slippery Slope: Compressing Looped Models](https://arxiv.org/abs/2609.39277)

```{toctree}
:maxdepth: 1

readme
device
reference
dataset
energy
pricing
repair
glossary
```
