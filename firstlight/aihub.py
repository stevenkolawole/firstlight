"""The device run on Qualcomm AI Hub: compile a build, run iterations on a device, keep states."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .host import _answer, _start_session
from .model import Spec

logger = logging.getLogger(__name__)

SCHEMA = 1
# The value of AI Hub's --target_runtime for each toolchain.
TOOLCHAINS = {"qnn": "qnn_dlc", "tflite": "tflite"}
# The check reads the hidden state after iteration 2, so a device run has at least 2 iterations.
ITERATIONS = 2
# The arrays of the states file that are not states; a state cannot have one of these names.
RESERVED = {"iteration_1", "iteration_2", "predictions", "halt", "toolchain", "toolchain_version"}


@dataclass(frozen=True)
class DeviceRun:
    """The result of a device run.

    Parameters
    ----------
    states : Path
        The file that ``firstlight check --states`` reads.
    jobs : Path
        The file of the AI Hub job ids.
    ms_per_iteration : tuple[float, ...]
        The time of one iteration on the device for each iteration, in milliseconds, from the
        profile of its inference job.
    job_ids : tuple[str, ...]
        The compile job and the inference job of each iteration.
    toolchain_version : str | None
        The toolchain version that the compile job used, from the compiled model, or None when
        AI Hub does not give it (TFLite).
    """

    states: Path
    jobs: Path
    ms_per_iteration: tuple[float, ...]
    job_ids: tuple[str, ...]
    toolchain_version: str | None


def jobs_path(states: str | Path) -> Path:
    """Return the file of the job ids for the states file ``states``: ``<name>.jobs.json``."""
    states = Path(states)
    return states.with_name(f"{states.stem}.jobs.json")


def device_run(
    spec: Spec,
    build: str | Path,
    device: str,
    inputs: dict[str, np.ndarray],
    out: str | Path,
    toolchain: str = "qnn",
    compile_job: str | None = None,
    iterations: int = ITERATIONS,
) -> DeviceRun:
    """Compile ``build`` on AI Hub, run ``iterations`` iterations on ``device``, write the states.

    Each iteration is one inference job on all the inputs. The host gives the hidden state that
    the device returned after an iteration to the job of the next iteration. The job ids go to
    ``<out stem>.jobs.json`` when each job starts, so a second call with the same arguments
    uses the jobs that finished and starts only the others. A job that failed starts again.

    When the compiled build takes an input as an integer type with a scale and a zero point, the
    float feed is quantized with them. An integer output with a scale is dequantized, so the
    states are float32 in the units of the host run.

    Parameters
    ----------
    spec : Spec
        The looped model. Its start gives the hidden state before iteration 1.
    build : str | Path
        The ONNX graph of one iteration to compile. It takes and gives the names of ``spec``.
    device : str
        The name of the device on AI Hub, for example "Samsung Galaxy S25".
    inputs : dict[str, np.ndarray]
        One array for each task input, with the N inputs on axis 0.
    out : str | Path
        The .npz file to write: ``iteration_1`` and ``iteration_2``, the check state with N on
        axis 0 and no batch axis; one array for each state of the spec, by its name, with the
        state after the last iteration (N on axis 0, then the shape that the graph takes), which
        ``firstlight repair`` continues from; and ``predictions`` of shape (iterations, N, ...)
        when the build gives ``logits``; ``halt`` of shape (iterations, N) when the spec has a
        halting output.
    toolchain : str
        A key of ``TOOLCHAINS``.
    compile_job : str | None
        The id of a finished compile job to use in place of a compile of ``build``. Then
        ``build`` gives only the names and the order of the outputs.
    iterations : int
        The number of iterations on the device, at least 2. The jobs of the first iterations of
        an earlier run with the same job file are used again.

    Returns
    -------
    DeviceRun
        The paths of the two files, the time per iteration and the job ids.

    Raises
    ------
    ImportError
        If ``qai_hub`` is not installed.
    ValueError
        If the toolchain is unknown, ``iterations`` is less than 2, the inputs do not fit the
        spec, the job file holds jobs of
        other arguments, or the device gives outputs or dtypes that the build does not have.
    RuntimeError
        If an AI Hub job fails.
    """
    try:
        import qai_hub as hub
    except ImportError as error:
        raise ImportError(
            "The device run needs qai_hub. Install it with: pip install 'firstlight[aihub]'"
        ) from error
    if toolchain not in TOOLCHAINS:
        raise ValueError(f"The toolchain {toolchain!r} is not one of {sorted(TOOLCHAINS)}.")
    if iterations < ITERATIONS:
        raise ValueError(
            f"The device run needs at least {ITERATIONS} iterations, not {iterations}."
        )
    import onnx

    build, out = Path(build), Path(out)
    if clash := set(spec.states) & RESERVED:
        raise ValueError(
            f"The states {sorted(clash)} have the names of other arrays of the states file."
        )
    spec, feed, n = _first_feed(spec, build, inputs)
    graph = onnx.load(build, load_external_data=False).graph
    names = [o.name for o in graph.output]

    path = jobs_path(out)
    key = {
        "device": device,
        "toolchain": toolchain,
        "build_sha256": _build_digest(build, graph),
        "feed_sha256": _digest(feed),
        "compile_job": compile_job,
    }
    record = _load(path, key, str(hub.__version__))
    if compile_job is not None and "compile" not in record:
        record["compile"] = compile_job
    target = TOOLCHAINS[toolchain]
    target_device = hub.Device(device)
    compiled = _finished(
        hub,
        record,
        path,
        "compile",
        lambda: (
            _given_failed(compile_job)
            if compile_job is not None
            else hub.submit_compile_job(
                model=str(build),
                device=target_device,
                options=f"--target_runtime {target}",
                name=f"firstlight_{build.stem}_{target}",
            )
        ),
    )
    if "toolchain_version" not in record:
        metadata = compiled.get_target_model().metadata
        # The keys are members of qai_hub's ModelMetadataKey; their names end the text.
        by_name = {str(k).split(".")[-1]: v for k, v in metadata.items()}
        version = by_name.get("QAIRT_SDK_VERSION")
        if version is None and toolchain == "qnn":
            raise RuntimeError(
                f"The QNN compile job {record['compile']} gives no QAIRT_SDK_VERSION in the "
                f"metadata of its model: {sorted(by_name)}."
            )
        record["toolchain_version"] = version
        _save(path, record)
    shapes = compiled.get_target_shapes()
    model = compiled.get_target_model()
    in_specs, out_specs = _tensor_specs(model.input_spec), _tensor_specs(model.output_spec)
    kept, answers, halts, ms = [], [], [], []
    for it in range(1, iterations + 1):
        ordered = {}
        for name, (_, dtype) in shapes.items():
            if name not in feed:
                raise ValueError(
                    f"The compiled build {build} takes the input {name!r}, which is not a state "
                    f"or a task input of the spec: {sorted(feed)}."
                )
            given = feed[name]
            want = np.dtype(dtype)
            if want.kind in "iu" and all(a.dtype.kind == "f" for a in given):
                given = [_quantize(a, in_specs.get(name), name, want) for a in given]
            got = {a.dtype for a in given}
            if got != {np.dtype(dtype)}:
                raise ValueError(
                    f"The compiled build takes {name!r} as {dtype}, but the feed of iteration "
                    f"{it} gives {sorted(map(str, got))}."
                )
            ordered[name] = given
        job = _finished(
            hub,
            record,
            path,
            f"iteration_{it}",
            lambda ordered=ordered, it=it: hub.submit_inference_job(
                model=model,
                device=target_device,
                inputs=ordered,
                name=f"firstlight_{build.stem}_{target}_iteration_{it}",
            ),
        )
        given = _named(job.download_output_data(), names, n)
        states_out = {f"{s}_out" for s in spec.states}
        given = {
            name: [
                _dequantize(
                    x, out_specs.get(name, out_specs.get(f"output_{k}")), name, name in states_out
                )
                for x in given[name]
            ]
            for k, name in enumerate(names)
        }
        state = {s: [x.astype(np.float32) for x in given[f"{s}_out"]] for s in spec.states}
        if it <= ITERATIONS:
            kept.append(np.stack([x[0] for x in state[spec.check_state]]))
        if "logits" in given:
            answers.append(np.stack([_answer(x, spec.classes_axis) for x in given["logits"]]))
        if spec.halt and spec.halt in given:
            halts.append(np.array([float(x.reshape(-1)[0]) for x in given[spec.halt]]))
        profile = job.download_profile()
        ms.append(profile["execution_summary"]["estimated_inference_time"] / 1000)
        feed.update(state)
    arrays = {"iteration_1": kept[0], "iteration_2": kept[1]}
    arrays.update({s: np.stack(feed[s]) for s in spec.states})
    if answers:
        arrays["predictions"] = np.stack(answers)
    if halts:
        arrays["halt"] = np.stack(halts)
    arrays["toolchain"] = np.array(toolchain)
    if record["toolchain_version"] is not None:
        arrays["toolchain_version"] = np.array(record["toolchain_version"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    ids = tuple(record[k] for k in ("compile", *(f"iteration_{i + 1}" for i in range(iterations))))
    return DeviceRun(
        states=out,
        jobs=path,
        ms_per_iteration=tuple(ms),
        job_ids=ids,
        toolchain_version=record["toolchain_version"],
    )


def _first_feed(
    spec: Spec, build: Path, inputs: dict[str, np.ndarray]
) -> tuple[Spec, dict[str, list[np.ndarray]], int]:
    """Return the spec of ``build``, the feed of iteration 1 for each input, and the input count.

    Raises
    ------
    ValueError
        If ``build`` does not obey the spec, or the inputs miss a task input or have different
        counts.
    """
    spec = dataclasses.replace(spec, graph=build)
    spec.validate()
    if missing := set(spec.inputs) - set(inputs):
        raise ValueError(f"The inputs miss the task inputs {sorted(missing)}.")
    counts = {k: len(inputs[k]) for k in spec.inputs}
    if len(set(counts.values())) != 1:
        raise ValueError(f"The inputs have different counts: {counts}.")
    n = next(iter(counts.values()))
    start = _start_session(spec)
    feed = {k: [inputs[k][i] for i in range(n)] for k in spec.inputs}
    firsts = [start({k: inputs[k][i] for k in spec.inputs}) for i in range(n)]
    feed.update({s: [f[s] for f in firsts] for s in spec.states})
    return spec, feed, n


def _tensor_specs(spec: dict[Any, list[Any]]) -> dict[str, Any]:
    """Return the tensor specs of a compiled model by tensor name, from all of its graphs."""
    return {t.name: t for tensors in spec.values() for t in tensors}


def _quantize(x: np.ndarray, tensor: Any, name: str, dtype: np.dtype) -> np.ndarray:
    """Return ``x`` on the integer grid of ``tensor``: round(x / scale) + zero point, clipped.

    A zero point that the compiled model does not give is 0.

    Raises
    ------
    ValueError
        If the compiled model gives no scale for the input ``name``.
    """
    if tensor is None or tensor.scale is None:
        raise ValueError(
            f"The compiled build takes {name!r} as {dtype}, but gives no scale and zero point "
            "for it, so the float feed cannot be quantized."
        )
    info = np.iinfo(dtype)
    q = np.round(x / tensor.scale) + (tensor.zero_point or 0)
    return np.clip(q, info.min, info.max).astype(dtype)


def _dequantize(x: np.ndarray, tensor: Any, name: str, state: bool) -> np.ndarray:
    """Return an integer output with a scale as (x - zero point) * scale, else ``x`` unchanged.

    A zero point that the compiled model does not give is 0.

    Raises
    ------
    ValueError
        If ``name`` is an output of the hidden state, is an integer type, and has no scale: its
        raw integers are not in the units of the host run.
    """
    if x.dtype.kind not in "iu":
        return x
    if tensor is None or tensor.scale is None:
        if state:
            raise ValueError(
                f"The device gave the state output {name!r} as {x.dtype}, but the compiled "
                "model gives no scale for it, so it cannot be dequantized."
            )
        return x
    zero = tensor.zero_point or 0
    return ((x.astype(np.float32) - zero) * tensor.scale).astype(np.float32)


def _given_failed(job_id: str) -> Any:
    """Stop the run: the compile job that the caller gave did not succeed.

    Raises
    ------
    RuntimeError
        Always, with the id of the job.
    """
    raise RuntimeError(
        f"The compile job {job_id} did not succeed. The device run does not compile the build "
        "in its place."
    )


def _build_digest(build: Path, graph: Any) -> str:
    """Return the sha256 of the graph file and of each external data file that it names."""
    h = hashlib.sha256(build.read_bytes())
    locations = {
        entry.value
        for t in graph.initializer
        if t.data_location == t.EXTERNAL
        for entry in t.external_data
        if entry.key == "location"
    }
    for location in sorted(locations):
        h.update(location.encode())
        h.update((build.parent / location).read_bytes())
    return h.hexdigest()


def _digest(feed: dict[str, list[np.ndarray]]) -> str:
    """Return the sha256 of the arrays of a feed, by name, dtype, shape and bytes."""
    h = hashlib.sha256()
    for name in sorted(feed):
        for a in feed[name]:
            h.update(f"{name}|{a.dtype}|{a.shape}|".encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _load(path: Path, key: dict[str, str], version: str) -> dict[str, Any]:
    """Read the job record at ``path``, or start one; refuse a record of other arguments."""
    if not path.exists():
        return {"schema": SCHEMA, "qai_hub_version": version, **key, "failed": []}
    record = json.loads(path.read_text())
    if record.get("schema") != SCHEMA:
        raise ValueError(
            f"{path} has the schema {record.get('schema')!r}, not {SCHEMA}. Remove the file."
        )
    for k, v in key.items():
        if record.get(k) != v:
            raise ValueError(
                f"{path} holds the jobs of another run: its {k} is {record.get(k)!r}, this "
                f"run has {v!r}. Give another output file, or remove {path}."
            )
    return record


def _save(path: Path, record: dict[str, Any]) -> None:
    """Write the job record, so that an interrupted run keeps each job that started."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(path)


def _finished(
    hub: Any, record: dict[str, Any], path: Path, name: str, submit: Callable[[], Any]
) -> Any:
    """Return the finished job ``name`` of the record, or start it and wait for it.

    Raises
    ------
    RuntimeError
        If the job fails. Its id stays in the record, and the next run starts it again.
    """
    if job_id := record.get(name):
        job = hub.get_job(job_id)
        status = job.wait()
        if status.success:
            logger.info("use the finished job %s (%s)", job_id, name)
            return job
        record["failed"].append({"name": name, "job_id": job_id, "message": status.message})
        logger.warning("the job %s (%s) failed; start it again", job_id, name)
    job = submit()
    record[name] = job.job_id
    _save(path, record)
    status = job.wait()
    if not status.success:
        raise RuntimeError(f"The AI Hub job {job.job_id} ({name}) failed: {status.message}")
    return job


def _named(data: dict[str, list[np.ndarray]], names: list[str], n: int) -> dict[str, Any]:
    """Return the outputs of an inference job by the names of the build's outputs.

    QNN gives the outputs as ``output_0``, ``output_1``, and so on, in the order of the graph.

    Raises
    ------
    ValueError
        If the names are neither the build's names nor ``output_<k>`` for each output, or an
        output does not hold one array for each input.
    """
    if set(data) != set(names):
        numbered = [f"output_{k}" for k in range(len(names))]
        if set(data) != set(numbered):
            raise ValueError(
                f"The device gave the outputs {sorted(data)}, but the build gives {names}."
            )
        data = {name: data[k] for name, k in zip(names, numbered)}
    for name, arrays in data.items():
        if len(arrays) != n:
            raise ValueError(f"The device gave {len(arrays)} arrays of {name!r} for {n} inputs.")
    return data
