"""Write the iteration contract (graph, start and spec) from a PyTorch function of one iteration."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .model import Spec


def export(
    iteration: Callable[[dict[str, Any], dict[str, Any]], Mapping[str, Any]],
    example_state: Mapping[str, Any],
    example_inputs: Mapping[str, Any],
    folder: str | Path,
    *,
    start: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    check_state: str | None = None,
    halt: str | None = None,
    limit: int | None = None,
    classes_axis: int = -1,
) -> Spec:
    """Export one iteration of a PyTorch looped model as the graph, start and spec of the contract.

    Parameters
    ----------
    iteration : callable
        One iteration, a function or a method of a ``torch.nn.Module``.
        ``iteration(state, inputs)`` takes two dicts of tensors, the hidden state and the task
        inputs, and returns a dict that holds each tensor of the hidden state by the same name,
        and optionally ``logits`` and the halting output ``halt``.
    example_state : Mapping[str, torch.Tensor]
        Each tensor of the hidden state, with a batch axis of 1. Without ``start``, this is the
        hidden state before iteration 1, and it is written to ``start.npz``.
    example_inputs : Mapping[str, torch.Tensor]
        Each task input, with a batch axis of 1.
    folder : str | Path
        The folder that gets ``step.onnx``, ``start.npz`` or ``start.onnx``, and ``spec.json``.
    start : callable | None
        For a hidden state that depends on the inputs: ``start(inputs)`` returns the hidden state
        before iteration 1 as a dict. It is exported to ``start.onnx``.
    check_state : str | None
        The tensor of the hidden state that the check compares. It can be left out only when the
        hidden state has one tensor.
    halt, limit, classes_axis
        Written to the spec as they are (see the keys of the spec in the README).

    Returns
    -------
    Spec
        The spec as ``Spec.load`` reads it, after ``Spec.validate``.

    Raises
    ------
    ValueError
        If ``check_state`` is missing with more than one tensor of the hidden state, if
        ``iteration`` does not return each tensor of the hidden state, or the halting output, or
        if the exported graph does not give the output of ``iteration`` over 2 iterations.
    """
    import torch

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    states, inputs = list(example_state), list(example_inputs)
    if check_state is None:
        if len(states) != 1:
            raise ValueError(
                f"Give check_state: the hidden state has {len(states)} tensors {states}."
            )
        check_state = states[0]
    with torch.no_grad():
        first = dict(iteration(dict(example_state), dict(example_inputs)))
    if missing := set(states) - set(first):
        raise ValueError(f"The iteration does not return the tensors {sorted(missing)}.")
    if halt is not None and halt not in first:
        raise ValueError(f"The iteration does not return the halting output {halt!r}.")
    extra = [k for k in ("logits", halt) if k is not None and k in first]
    outputs = [*states, *extra]

    class Iteration(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # The weights of a method's module go into the graph as weights, not as constants.
            self.owner = _module(iteration)

        def forward(self, *tensors):
            out = iteration(dict(zip(states, tensors)), dict(zip(inputs, tensors[len(states) :])))
            return tuple(out[k] for k in outputs)

    args = (*example_state.values(), *example_inputs.values())
    torch.onnx.export(
        Iteration().eval(), args, str(folder / "step.onnx"), dynamo=False,
        input_names=[*states, *inputs],
        output_names=[f"{s}_out" for s in states] + extra,
    )  # fmt: skip
    _keep_inputs(folder / "step.onnx", example_inputs)
    if start is None:
        start_file = "start.npz"
        np.savez(folder / start_file, **{k: v.detach().numpy() for k, v in example_state.items()})
    else:
        start_file = "start.onnx"

        class Start(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.owner = _module(start)

            def forward(self, *tensors):
                out = start(dict(zip(inputs, tensors)))
                return tuple(out[k] for k in states)

        torch.onnx.export(
            Start().eval(), tuple(example_inputs.values()), str(folder / start_file),
            dynamo=False, input_names=inputs, output_names=states,
        )  # fmt: skip
    spec = {
        "graph": "step.onnx",
        "states": states,
        "inputs": inputs,
        "check_state": check_state,
        "start": start_file,
        "halt": halt,
        "limit": limit,
        "classes_axis": classes_axis,
    }
    (folder / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    loaded = Spec.load(folder / "spec.json")
    loaded.validate()
    _compare(loaded, iteration, start, example_state, example_inputs)
    return loaded


def _keep_inputs(path: Path, example_inputs: Mapping[str, Any]) -> None:
    """Add each task input that the iteration does not use to the graph: the contract needs it.

    In a Universal Transformer, for example, the input tokens enter only the start.
    """
    import onnx
    from onnx import helper

    model = onnx.load(path)
    have = {i.name for i in model.graph.input}
    for name, value in example_inputs.items():
        if name not in have:
            array = value.detach().numpy()
            kind = helper.np_dtype_to_tensor_dtype(array.dtype)
            model.graph.input.append(helper.make_tensor_value_info(name, kind, list(array.shape)))
    onnx.save(model, path)


def _module(function):
    """Return the torch.nn.Module of a bound method, or None."""
    import torch

    owner = getattr(function, "__self__", None)
    return owner if isinstance(owner, torch.nn.Module) else None


def _compare(spec, iteration, start, example_state, example_inputs) -> None:
    """Run 2 iterations in PyTorch and in ONNX Runtime from the start; raise if they differ."""
    import onnxruntime as ort
    import torch

    from .host import _start_session

    feed = {k: v.detach().numpy() for k, v in example_inputs.items()}
    session = ort.InferenceSession(str(spec.graph), providers=["CPUExecutionProvider"])
    names = [f"{s}_out" for s in spec.states]
    graph_state = _start_session(spec)(feed)
    with torch.no_grad():
        state = dict(start(dict(example_inputs)) if start else example_state)
        for it in (1, 2):
            state = {s: dict(iteration(state, dict(example_inputs)))[s] for s in spec.states}
            graph_state = dict(zip(spec.states, session.run(names, {**graph_state, **feed})))
            want, got = state[spec.check_state].numpy(), graph_state[spec.check_state]
            diff = float(np.abs(want - got).max())
            if diff > 1e-4 * max(1.0, float(np.abs(want).max())):
                raise ValueError(
                    f"The exported graph gives {spec.check_state!r} after iteration {it} with a "
                    f"largest difference of {diff:.3g} from the PyTorch iteration. Control flow "
                    "that depends on tensor values, and random numbers, do not export; write them "
                    "as tensor operations and fixed tensors."
                )
