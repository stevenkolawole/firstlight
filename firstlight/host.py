"""The fp32 host run: run a looped model to its limit; keep what the check and pricing need."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import Spec

SCHEMA = 1


@dataclass(frozen=True)
class Reference:
    """The record of a host run on N inputs.

    Parameters
    ----------
    predictions : np.ndarray | None
        The answer after each iteration, shape (limit, N, ...): the argmax of ``logits`` on its
        classes axis, or None for a graph with no ``logits``.
    accuracy : np.ndarray | None
        The fraction of inputs answered correctly after each iteration, shape (limit,), or None
        with no answers. An answer is correct when every position equals the correct answer. A
        position whose correct answer is negative is not scored.
    halt : np.ndarray | None
        The halting output after each iteration, shape (limit, N), or None for a model with no
        halting output.
    states : np.ndarray
        The check state after iterations 1 and 2, shape (2, N, ...).
    """

    predictions: np.ndarray | None
    accuracy: np.ndarray | None
    halt: np.ndarray | None
    states: np.ndarray

    def save(self, path: str | Path, spec: Spec) -> None:
        """Write the reference to an .npz file with a record of how it was made.

        The record is one line of JSON in the array ``record``: the schema version, the
        versions of FirstLight and ONNX Runtime, the sha256 of the graph, the limit, and the
        number of inputs. The file holds no pickled object.
        """
        from importlib.metadata import version

        record = {
            "schema": SCHEMA,
            "firstlight_version": version("firstlight"),
            "onnxruntime_version": version("onnxruntime"),
            "graph_sha256": _sha256(spec.graph),
            "limit": spec.limit,
            "inputs": len(self.states[0]),
        }
        arrays = {k: getattr(self, k) for k in ("predictions", "accuracy", "halt", "states")}
        np.savez(
            path,
            record=np.array(json.dumps(record)),
            **{k: v for k, v in arrays.items() if v is not None},
        )

    @classmethod
    def load(cls, path: str | Path, spec: Spec) -> Reference:
        """Read a reference that ``save`` wrote for the graph and the limit of ``spec``.

        Raises
        ------
        ValueError
            If the file has no record, a schema version other than the current one, or was made
            from another graph or with another limit.
        """
        with np.load(path, allow_pickle=False) as z:
            if "record" not in z.files:
                raise ValueError(f"{path} holds no record; it was not written by Reference.save.")
            record = json.loads(str(z["record"]))
            arrays = {
                k: z[k] if k in z.files else None for k in ("predictions", "accuracy", "halt")
            }
            states = z["states"]
        if record.get("schema") != SCHEMA:
            raise ValueError(
                f"{path} has the schema {record.get('schema')!r}, not {SCHEMA}. Run the host again."
            )
        if record["graph_sha256"] != (sha := _sha256(spec.graph)):
            raise ValueError(
                f"{path} was made from a graph with sha256 {record['graph_sha256']}, but "
                f"{spec.graph} has {sha}."
            )
        if record["limit"] != spec.limit:
            raise ValueError(
                f"{path} was made with the limit {record['limit']}, "
                f"but the spec gives {spec.limit}."
            )
        return cls(states=states, **arrays)


def host_run(
    spec: Spec, inputs: dict[str, np.ndarray], answers: np.ndarray | None = None
) -> Reference:
    """Run the graph of ``spec`` in fp32 with ONNX Runtime, one input at a time, to its limit.

    Parameters
    ----------
    spec : Spec
        The looped model.
    inputs : dict[str, np.ndarray]
        One array for each task input, with the N inputs on axis 0. Each item along axis 0 has
        the shape that the graph takes.
    answers : np.ndarray | None
        The correct answer of each input, shape (N, ...), or None.

    Returns
    -------
    Reference
        The answers, the accuracy and the halting output after each iteration, and the check
        state after iterations 1 and 2.

    Raises
    ------
    ValueError
        If ``inputs`` does not hold each task input of the spec, if an input does not have the
        shape that the graph takes, if the inputs or the answers have different counts, or if the
        limit is missing or less than 2 (the check reads iteration 2), or if there are answers
        and the graph gives no ``logits``.
    """
    import onnxruntime as ort

    spec.validate()
    if spec.limit is None:
        raise ValueError("The spec gives no 'limit'; the host run needs one.")
    if spec.limit < 2:
        raise ValueError(f"The limit is {spec.limit}; the host run needs at least 2 iterations.")
    if missing := set(spec.inputs) - set(inputs):
        raise ValueError(f"The inputs miss the task inputs {sorted(missing)}.")
    counts = {k: len(inputs[k]) for k in spec.inputs}
    if len(set(counts.values())) != 1:
        raise ValueError(f"The inputs have different counts: {counts}.")
    n = next(iter(counts.values()))
    if answers is not None and len(answers) != n:
        raise ValueError(f"There are {len(answers)} answers for {n} inputs.")
    session = ort.InferenceSession(str(spec.graph), providers=["CPUExecutionProvider"])
    for i in session.get_inputs():
        if i.name not in spec.inputs:
            continue
        per, want = inputs[i.name].shape[1:], [d if isinstance(d, int) else None for d in i.shape]
        if len(per) != len(want) or any(w is not None and w != p for p, w in zip(per, want)):
            raise ValueError(
                f"The input {i.name!r} has the shape {per} for each input, but the graph takes "
                f"{want}. Stack one array of the graph's shape (with its batch axis of 1) for "
                f"each input on axis 0."
            )
    logits = ["logits"] if "logits" in {o.name for o in session.get_outputs()} else []
    if answers is not None and not logits:
        raise ValueError("The graph gives no output 'logits'; the accuracy needs it.")
    first = _start_session(spec)
    names = [f"{s}_out" for s in spec.states] + logits + ([spec.halt] if spec.halt else [])
    predictions, halt, states = [], [], []
    for i in range(n):
        feed = {k: inputs[k][i] for k in spec.inputs}
        state = first(feed)
        p, h, kept = [], [], []
        for it in range(spec.limit):
            out = dict(zip(names, session.run(names, {**state, **feed})))
            state = {s: out[f"{s}_out"] for s in spec.states}
            if logits:
                p.append(_answer(out["logits"], spec.classes_axis))
            if spec.halt:
                h.append(float(out[spec.halt].reshape(-1)[0]))
            if it < 2:
                kept.append(state[spec.check_state][0])
        predictions.append(p)
        halt.append(h)
        states.append(kept)
    pred = np.array(predictions).swapaxes(0, 1) if logits else None
    accuracy = None if answers is None else _accuracy(pred, answers)
    return Reference(
        predictions=pred,
        accuracy=accuracy,
        halt=np.array(halt).T if spec.halt else None,
        states=np.array(states).swapaxes(0, 1),
    )


def _sha256(path: Path) -> str:
    """Return the sha256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Repair:
    """The answers of a repair: fp32 iterations that continue a build's run.

    Parameters
    ----------
    predictions : np.ndarray
        The answer after each fp32 iteration, shape (iterations, N, ...).
    accuracy : np.ndarray | None
        The fraction of inputs answered correctly after each fp32 iteration, shape
        (iterations,), or None with no answers. It is scored as in ``host_run``.
    """

    predictions: np.ndarray
    accuracy: np.ndarray | None


def repair(
    spec: Spec,
    states: dict[str, np.ndarray],
    inputs: dict[str, np.ndarray],
    iterations: int,
    answers: np.ndarray | None = None,
    threads: int = 0,
) -> Repair:
    """Continue a build's run with ``iterations`` fp32 iterations of the graph of ``spec``.

    The fp32 iterations start from the state that the build gave after its last iteration, for
    example the state arrays of a ``firstlight device`` states file, and run in ONNX Runtime on
    the host, one input at a time.

    Parameters
    ----------
    spec : Spec
        The looped model. Its graph is the fp32 graph.
    states : dict[str, np.ndarray]
        One array for each state of the spec, with the N inputs on axis 0. Each item along axis
        0 has the shape that the graph takes.
    inputs : dict[str, np.ndarray]
        One array for each task input, with the N inputs on axis 0.
    iterations : int
        The number of fp32 iterations, at least 1.
    answers : np.ndarray | None
        The correct answer of each input, shape (N, ...), or None.
    threads : int
        The number of ONNX Runtime threads; 0 lets ONNX Runtime choose.

    Returns
    -------
    Repair
        The answer and the accuracy after each fp32 iteration.

    Raises
    ------
    ValueError
        If a state or a task input is missing, the counts differ, ``iterations`` is less than 1,
        or the graph gives no ``logits``.
    """
    import onnxruntime as ort

    spec.validate()
    if iterations < 1:
        raise ValueError(f"The repair needs at least 1 fp32 iteration, not {iterations}.")
    if missing := (set(spec.states) - set(states)) | (set(spec.inputs) - set(inputs)):
        raise ValueError(f"The repair misses the states or task inputs {sorted(missing)}.")
    counts = {
        k: len(v) for k, v in {**states, **inputs}.items() if k in (*spec.states, *spec.inputs)
    }
    if answers is not None:
        counts["answers"] = len(answers)
    if len(set(counts.values())) != 1:
        raise ValueError(f"The states, inputs and answers have different counts: {counts}.")
    n = next(iter(counts.values()))
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(spec.graph), options, providers=["CPUExecutionProvider"])
    if "logits" not in {o.name for o in session.get_outputs()}:
        raise ValueError("The graph gives no output 'logits'; the repair gives answers from it.")
    names = [f"{s}_out" for s in spec.states] + ["logits"]
    predictions = []
    for i in range(n):
        feed = {k: inputs[k][i] for k in spec.inputs}
        state = {s: states[s][i].astype(np.float32) for s in spec.states}
        p = []
        for _ in range(iterations):
            out = dict(zip(names, session.run(names, {**state, **feed})))
            state = {s: out[f"{s}_out"] for s in spec.states}
            p.append(_answer(out["logits"], spec.classes_axis))
        predictions.append(p)
    pred = np.array(predictions).swapaxes(0, 1)
    return Repair(pred, None if answers is None else _accuracy(pred, answers))


def _accuracy(pred: np.ndarray, answers: np.ndarray) -> np.ndarray:
    """Return the fraction of inputs with every scored position correct, for each iteration.

    ``pred`` has the shape (iterations, N, ...). A position whose correct answer is negative is
    not scored.
    """
    hits = (pred == answers[None]) | (answers[None] < 0)
    return hits.reshape(len(pred), len(answers), -1).all(-1).mean(1)


def _answer(logits: np.ndarray, classes_axis: int) -> np.ndarray:
    """Return the answer of one input from its ``logits``, which have a batch axis of 1."""
    return logits.argmax(classes_axis)[0]


def _start_session(spec: Spec) -> Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Return a function from one input's task inputs to the hidden state before iteration 1."""
    if spec.start.suffix.lower() == ".onnx":
        import onnxruntime as ort

        session = ort.InferenceSession(str(spec.start), providers=["CPUExecutionProvider"])
        wanted = [i.name for i in session.get_inputs()]
        return lambda feed: dict(
            zip(spec.states, session.run(list(spec.states), {k: feed[k] for k in wanted}))
        )
    with np.load(spec.start) as z:
        start = {s: z[s] for s in spec.states}
    return lambda feed: dict(start)
