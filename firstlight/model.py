"""The iteration contract: one ONNX graph of one iteration, described by a spec file."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Spec:
    """A looped model as FirstLight runs it.

    Parameters
    ----------
    graph : Path
        The ONNX graph of one iteration. It takes each state and each input by name, and gives
        ``<state>_out`` for each state, the halting output if there is one, and ``logits`` when
        the accuracy is measured.
    states : tuple[str, ...]
        The names of the tensors that make up the hidden state.
    inputs : tuple[str, ...]
        The names of the task inputs, which stay the same in each iteration.
    check_state : str
        The tensor of the hidden state that the check compares with the reference.
    start : Path
        The hidden state before the first iteration: an .npz file with one array for each tensor,
        or an ONNX graph that takes task inputs and gives each tensor by its name.
    halt : str | None
        The output that halts an input when it is more than 0, or None for a model with no halting.
    limit : int | None
        The maximum number of iterations, at least 1, or None. The check does not need it.
    classes_axis : int
        The axis of ``logits`` that holds the classes.
    thresholds : dict | None
        The thresholds that the last ``firstlight calibrate`` wrote: ``cosine``, ``agreement``
        when the graph gives ``logits``, and ``set_on``, the files of the correct builds and
        whether each was run or read from ``--states``. ``toolchain`` and ``version`` name the
        toolchain and version that the states were recorded with, when ``calibrate`` read them.
        None before a calibration.
    """

    graph: Path
    states: tuple[str, ...]
    inputs: tuple[str, ...]
    check_state: str
    start: Path
    halt: str | None = None
    limit: int | None = None
    classes_axis: int = -1
    thresholds: dict | None = None

    @classmethod
    def load(cls, path: str | Path) -> Spec:
        """Read a spec file. Relative paths in it are relative to the folder of the file.

        Raises
        ------
        ValueError
            If the file has a key that is not a field of the spec, misses one of the five that
            the check needs, or has a limit that is not a whole number of at least 1.
        """
        path = Path(path)
        raw = json.loads(path.read_text())
        fields = {f.name for f in dataclasses.fields(cls)}
        if unknown := set(raw) - fields:
            raise ValueError(f"The spec {path} has unknown keys {sorted(unknown)}.")
        if missing := {"graph", "states", "inputs", "check_state", "start"} - set(raw):
            raise ValueError(f"The spec {path} misses the keys {sorted(missing)}.")
        limit = raw.get("limit")
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
        ):
            raise ValueError(
                f"The limit in {path} must be a whole number of at least 1, not {limit!r}."
            )
        thresholds = raw.get("thresholds")
        if thresholds is not None:
            ranges = {"cosine": (-1, 1), "agreement": (0, 1)}
            values = (
                {
                    k: v
                    for k, v in thresholds.items()
                    if k not in ("set_on", "toolchain", "version")
                }
                if isinstance(thresholds, dict)
                else {}
            )
            if (
                not isinstance(thresholds, dict)
                or "cosine" not in thresholds
                or set(values) - set(ranges)
                or not isinstance(thresholds.get("set_on", []), list)
                or any(
                    not isinstance(thresholds.get(k, ""), str) for k in ("toolchain", "version")
                )
                or ("version" in thresholds) != ("toolchain" in thresholds)
                or any(
                    not isinstance(v, (int, float))
                    or isinstance(v, bool)
                    or not ranges[k][0] <= v <= ranges[k][1]
                    for k, v in values.items()
                )
            ):
                raise ValueError(
                    f"The thresholds in {path} must hold 'cosine' from -1 to 1 and optionally "
                    f"'agreement' from 0 to 1, a list 'set_on', and the strings 'toolchain' and "
                    f"'version' together, not {thresholds!r}."
                )
        return cls(
            graph=path.parent / raw["graph"],
            states=tuple(raw["states"]),
            inputs=tuple(raw["inputs"]),
            check_state=raw["check_state"],
            start=path.parent / raw["start"],
            halt=raw.get("halt"),
            limit=limit,
            classes_axis=raw.get("classes_axis", -1),
            thresholds=thresholds,
        )

    def validate(self) -> None:
        """Make sure that the graph and the start file obey the contract.

        A dimension that the graph names but does not fix is not compared.

        Raises
        ------
        ValueError
            If a name of the spec is not in the graph or repeats, if a tensor of the hidden state
            and its ``_out`` tensor have different fixed shapes, or if the start does not give
            each tensor with the graph's fixed shape. A start graph must also take only task
            inputs, with the shapes that the graph gives them.
        """
        import onnx

        model = onnx.load(self.graph, load_external_data=False)

        def dims(values):
            return {
                v.name: [d.dim_value or None for d in v.type.tensor_type.shape.dim] for v in values
            }

        def fits(a, b):
            return len(a) == len(b) and all(x is None or y is None or x == y for x, y in zip(a, b))

        ins, outs = dims(model.graph.input), dims(model.graph.output)
        if self.check_state not in self.states:
            raise ValueError(
                f"check_state {self.check_state!r} is not one of the states {self.states}."
            )
        names = (*self.states, *self.inputs)
        if len(set(names)) != len(names):
            raise ValueError(f"The states {self.states} and inputs {self.inputs} repeat a name.")
        for name in names:
            if name not in ins:
                raise ValueError(f"The graph has no input {name!r}; its inputs are {sorted(ins)}.")
        for name in (*(f"{s}_out" for s in self.states), *([self.halt] if self.halt else [])):
            if name not in outs:
                raise ValueError(
                    f"The graph has no output {name!r}; its outputs are {sorted(outs)}."
                )
        for s in self.states:
            if not fits(ins[s], outs[f"{s}_out"]):
                raise ValueError(
                    f"The input {s!r} has the shape {ins[s]}, "
                    f"but {s}_out has the shape {outs[f'{s}_out']}."
                )
        if self.start.suffix.lower() == ".onnx":
            first = onnx.load(self.start, load_external_data=False)
            s_ins, s_outs = dims(first.graph.input), dims(first.graph.output)
            if extra := set(s_ins) - set(self.inputs):
                raise ValueError(
                    f"The start graph takes {sorted(extra)}, which are not task inputs."
                )
            for name, shape in s_ins.items():
                if not fits(ins[name], shape):
                    raise ValueError(
                        f"The start graph takes {name!r} with the shape {shape}, "
                        f"but the graph takes it with the shape {ins[name]}."
                    )
            for s in self.states:
                if s not in s_outs:
                    raise ValueError(
                        f"The start graph has no output {s!r}; its outputs are {sorted(s_outs)}."
                    )
                if not fits(ins[s], s_outs[s]):
                    raise ValueError(
                        f"The start graph gives {s!r} the shape {s_outs[s]}, "
                        f"but the graph input {s!r} has the shape {ins[s]}."
                    )
            return
        with np.load(self.start) as start:
            if missing := set(self.states) - set(start.files):
                raise ValueError(f"The start file {self.start} has no array for {sorted(missing)}.")
            for s in self.states:
                if not fits(ins[s], list(start[s].shape)):
                    raise ValueError(
                        f"The start array {s!r} has the shape {list(start[s].shape)}, "
                        f"but the graph input {s!r} has the shape {ins[s]}."
                    )
