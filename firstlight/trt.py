"""Runs on an NVIDIA GPU with TensorRT: the device run (2 iterations, keep the states) and the
energy of one iteration from the GPU's energy counter."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .aihub import ITERATIONS, _build_digest, _first_feed, _save
from .host import _answer
from .model import Spec

logger = logging.getLogger(__name__)

SCHEMA = 1
PRECISIONS = ("fp32", "fp16", "int8")
INSTALL = "Install them with: pip install 'firstlight[tensorrt]'"
# The energy run, as in the paper's L40S windows: 10 s of the same work before the first repeat
# (clocks up, lazy CUDA set-up done), then each repeat reads the energy counter before and after.
WARMUP_S = 10.0
REPEATS = 3


@dataclass(frozen=True)
class GpuRun:
    """The result of a device run on TensorRT.

    Parameters
    ----------
    states : Path
        The file that ``firstlight check --states`` reads.
    record : Path
        The file of the engine record: the TensorRT version, the GPU, and the build digest.
    engine : Path
        The engine file that ran.
    ms_per_iteration : tuple[float, ...]
        The median time of one iteration on the GPU for each iteration, in milliseconds, without
        the copies to and from the host.
    toolchain_version : str
        The TensorRT version.
    gpu : str
        The name of the GPU.
    """

    states: Path
    record: Path
    engine: Path
    ms_per_iteration: tuple[float, ...]
    toolchain_version: str
    gpu: str


@dataclass(frozen=True)
class EnergyRun:
    """The energy of one iteration on the GPU, from NVML's total-energy counter.

    Parameters
    ----------
    engine : Path
        The engine file that ran.
    iterations : int
        The iterations in each repeat.
    mj_per_iteration : tuple[float, ...]
        The energy of the GPU over each repeat divided by its iterations, in mJ. It is the whole
        card's energy, with no idle power subtracted.
    ms_per_iteration : tuple[float, ...]
        The time of each repeat divided by its iterations, in ms.
    watts : tuple[float, ...]
        The mean power of the GPU over each repeat, in W.
    toolchain_version : str
        The TensorRT version.
    gpu : str
        The name of the GPU.
    """

    engine: Path
    iterations: int
    mj_per_iteration: tuple[float, ...]
    ms_per_iteration: tuple[float, ...]
    watts: tuple[float, ...]
    toolchain_version: str
    gpu: str


def record_path(states: str | Path) -> Path:
    """Return the file of the engine record for the states file ``states``: <name>.engine.json."""
    states = Path(states)
    return states.with_name(f"{states.stem}.engine.json")


def gpu_run(
    spec: Spec,
    build: str | Path,
    device: str,
    inputs: dict[str, np.ndarray],
    out: str | Path,
    precision: str | None = None,
    engine: str | Path | None = None,
) -> GpuRun:
    """Build ``build`` with TensorRT on this GPU, run 2 iterations, and write the states.

    The engine file goes to ``<out stem>.engine`` and its record to ``<out stem>.engine.json``.
    A second call with the same arguments uses the engine file and builds nothing. The host
    gives the hidden state that the GPU returned after iteration 1 to iteration 2.

    Parameters
    ----------
    spec : Spec
        The looped model. Its start gives the hidden state before iteration 1.
    build : str | Path
        The ONNX graph of one iteration. It takes and gives the names of ``spec``.
    device : str
        A part of the GPU name, for example "L40S". The run stops on another GPU.
    inputs : dict[str, np.ndarray]
        One array for each task input, with the N inputs on axis 0.
    out : str | Path
        The .npz file to write, as ``firstlight.aihub.device_run`` writes it.
    precision : str | None
        A member of ``PRECISIONS``: ``fp32``, ``fp16``, or ``int8``. ``int8`` sets the INT8 and
        FP16 flags and needs a graph with QuantizeLinear nodes (explicit INT8). Give it or
        ``engine``.
    engine : str | Path | None
        An engine file to run in place of a build. Then ``build`` gives only the names.

    Returns
    -------
    GpuRun
        The paths of the files, the time per iteration, the TensorRT version and the GPU.

    Raises
    ------
    ImportError
        If ``tensorrt`` or ``cuda-python`` is not installed.
    ValueError
        If the precision is not known or does not fit the graph, the GPU is not ``device``, the
        record holds another build, or the engine takes inputs that the feed does not give.
    RuntimeError
        If TensorRT does not build or load the engine, or a CUDA call fails.
    """
    trt, cudart = _modules()
    build, out = Path(build), Path(out)
    graph = _graph(build, precision, engine)
    spec, feed, n = _first_feed(spec, build, inputs)
    gpu = _gpu_name(cudart)
    if device.lower() not in gpu.lower():
        raise ValueError(f"The GPU is {gpu!r}, not the device {device!r}.")
    trt_logger = trt.Logger(trt.Logger.WARNING)
    path = record_path(out)
    if engine is not None:
        engine = Path(engine)
    else:
        engine = out.with_suffix(".engine")
        _engine_file(trt, trt_logger, build, graph, precision, gpu, engine, path)
    loaded = _load(trt, trt_logger, engine, gpu)
    kept, answers, ms = _iterate(trt, cudart, loaded, spec, feed, n, build)
    arrays = {"iteration_1": kept[0], "iteration_2": kept[1]}
    if answers:
        arrays["predictions"] = np.stack(answers)
    arrays["toolchain"] = np.array("tensorrt")
    arrays["toolchain_version"] = np.array(str(trt.__version__))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    if precision is None:
        _save(
            path,
            {
                "schema": SCHEMA,
                "toolchain": "tensorrt",
                "toolchain_version": str(trt.__version__),
                "gpu": gpu,
                "engine": str(engine),
                "engine_sha256": _sha256(engine),
            },
        )
    return GpuRun(
        states=out,
        record=path,
        engine=engine,
        ms_per_iteration=tuple(ms),
        toolchain_version=str(trt.__version__),
        gpu=gpu,
    )


def _graph(build: Path, precision: str | None, engine: str | Path | None) -> Any:
    """Return the ONNX graph of ``build`` after checking ``precision`` and ``engine``.

    Raises
    ------
    ValueError
        If both or neither of ``precision`` and ``engine`` are given, or the precision is not
        known or does not fit the graph.
    """
    import onnx

    if (precision is None) == (engine is None):
        raise ValueError("Give --precision or --engine for the toolchain tensorrt, not both.")
    if precision is not None and precision not in PRECISIONS:
        raise ValueError(f"The precision {precision!r} is not one of {list(PRECISIONS)}.")
    graph = onnx.load(build, load_external_data=False).graph
    if precision == "int8" and not any(node.op_type == "QuantizeLinear" for node in graph.node):
        raise ValueError(
            f"The graph {build} has no QuantizeLinear node. The precision int8 needs an explicit "
            "INT8 graph; FirstLight does not calibrate an implicit INT8 build."
        )
    return graph


def _engine_file(
    trt: Any,
    trt_logger: Any,
    build: Path,
    graph: Any,
    precision: str,
    gpu: str,
    engine: Path,
    record: Path,
) -> None:
    """Build ``build`` at ``precision`` into ``engine`` and write ``record``, or reuse both."""
    key = {
        "toolchain": "tensorrt",
        "toolchain_version": str(trt.__version__),
        "gpu": gpu,
        "build_sha256": _build_digest(build, graph),
        "precision": precision,
    }
    if _reuse(record, engine, key):
        return
    start = time.perf_counter()
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(_build(trt, trt_logger, build, precision))
    seconds = round(time.perf_counter() - start, 1)
    logger.info("built %s at %s in %s s", engine, precision, seconds)
    _save(record, {"schema": SCHEMA, **key, "engine_sha256": _sha256(engine)})


def _load(trt: Any, trt_logger: Any, engine: Path, gpu: str) -> Any:
    """Return the engine of the file ``engine``.

    Raises
    ------
    RuntimeError
        If TensorRT cannot load the file on this GPU.
    """
    loaded = trt.Runtime(trt_logger).deserialize_cuda_engine(engine.read_bytes())
    if loaded is None:
        raise RuntimeError(
            f"TensorRT {trt.__version__} cannot load the engine file {engine} on {gpu}. An engine "
            "file runs only with the TensorRT version and the GPU type that built it."
        )
    return loaded


def _modules() -> tuple[Any, Any]:
    """Return the ``tensorrt`` module and the CUDA runtime of ``cuda-python``.

    Raises
    ------
    ImportError
        If one of them is not installed.
    """
    try:
        import tensorrt as trt
    except ImportError as error:
        raise ImportError(f"The TensorRT run needs tensorrt and cuda-python. {INSTALL}") from error
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        try:
            from cuda import cudart  # cuda-python before 12.6
        except ImportError as error:
            raise ImportError(f"The TensorRT run needs cuda-python. {INSTALL}") from error
    return trt, cudart


def _call(cudart: Any, result: tuple[Any, ...]) -> Any:
    """Return the value of a CUDA call of cuda-python, which gives (error, value...).

    Raises
    ------
    RuntimeError
        If the error is not ``cudaSuccess``.
    """
    error, *values = result
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"A CUDA call failed: {error}.")
    return values[0] if values else None


def _gpu_name(cudart: Any) -> str:
    """Return the name of the current GPU, for example "NVIDIA L40S"."""
    props = _call(cudart, cudart.cudaGetDeviceProperties(_call(cudart, cudart.cudaGetDevice())))
    name = props.name
    return (name.decode() if isinstance(name, bytes) else str(name)).rstrip("\x00")


def _sha256(path: Path) -> str:
    """Return the sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reuse(path: Path, engine: Path, key: dict[str, Any]) -> bool:
    """Return True when the engine file and its record exist and the record holds ``key``.

    Raises
    ------
    ValueError
        If the record holds another schema, another build, TensorRT version, GPU or precision,
        or the engine file changed after the build.
    """
    if not (path.exists() and engine.exists()):
        return False
    record = json.loads(path.read_text())
    if record.get("schema") != SCHEMA:
        raise ValueError(
            f"{path} has the schema {record.get('schema')!r}, not {SCHEMA}. Remove the file."
        )
    for k, v in key.items():
        if record.get(k) != v:
            raise ValueError(
                f"{path} holds the engine of another build: its {k} is {record.get(k)!r}, this "
                f"run has {v!r}. Give another output file, or remove {path} and {engine}."
            )
    if record.get("engine_sha256") != _sha256(engine):
        raise ValueError(f"{engine} changed after its build. Remove {engine} and {path}.")
    logger.info("use the engine file %s", engine)
    return True


def _build(trt: Any, trt_logger: Any, build: Path, precision: str) -> bytes:
    """Return the engine of ``build`` at ``precision``, with TF32 off as in the paper's builds.

    Raises
    ------
    RuntimeError
        If TensorRT does not parse the graph or does not build the engine.
    """
    builder = trt.Builder(trt_logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, trt_logger)
    if not parser.parse_from_file(str(build)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT cannot parse {build}: {errors}")
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT built no engine of {build} at {precision}; see its log.")
    return bytes(serialized)


def _iterate(
    trt: Any,
    cudart: Any,
    engine: Any,
    spec: Spec,
    feed: dict[str, list[np.ndarray]],
    n: int,
    build: Path,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """Run 2 iterations on each input and return the check states, the answers and the times.

    Raises
    ------
    ValueError
        If the engine takes an input that the feed does not give, or with another dtype or shape.
    RuntimeError
        If an execution of the engine fails.
    """
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    ins = [k for k in names if engine.get_tensor_mode(k) == trt.TensorIOMode.INPUT]
    outs = [k for k in names if k not in ins]
    if missing := set(ins) - set(feed):
        raise ValueError(
            f"The engine of {build} takes the inputs {sorted(missing)}, which are not states or "
            f"task inputs of the spec: {sorted(feed)}."
        )
    dtypes = {k: np.dtype(trt.nptype(engine.get_tensor_dtype(k))) for k in names}
    shapes = {k: tuple(context.get_tensor_shape(k)) for k in names}
    h2d = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
    d2h = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
    stream = _call(cudart, cudart.cudaStreamCreate())
    pointers: dict[str, int] = {}
    kept, answers, ms = [], [], []
    try:
        for k in names:
            size = int(np.prod(shapes[k])) * dtypes[k].itemsize
            pointers[k] = int(_call(cudart, cudart.cudaMalloc(size)))
            context.set_tensor_address(k, pointers[k])
        for it in range(1, ITERATIONS + 1):
            given: dict[str, list[np.ndarray]] = {k: [] for k in outs}
            times = []
            for i in range(n):
                for k in ins:
                    a = np.ascontiguousarray(feed[k][i])
                    if a.dtype != dtypes[k] or a.shape != shapes[k]:
                        raise ValueError(
                            f"The engine of {build} takes {k!r} as {dtypes[k]} {shapes[k]}, but "
                            f"the feed gives {a.dtype} {a.shape} in iteration {it}."
                        )
                    _call(
                        cudart,
                        cudart.cudaMemcpyAsync(pointers[k], a.ctypes.data, a.nbytes, h2d, stream),
                    )
                _call(cudart, cudart.cudaStreamSynchronize(stream))
                start = time.perf_counter()
                if not context.execute_async_v3(int(stream)):
                    raise RuntimeError(f"TensorRT failed to run the engine of {build}.")
                _call(cudart, cudart.cudaStreamSynchronize(stream))
                times.append((time.perf_counter() - start) * 1000)
                for k in outs:
                    x = np.empty(shapes[k], dtypes[k])
                    _call(
                        cudart,
                        cudart.cudaMemcpyAsync(x.ctypes.data, pointers[k], x.nbytes, d2h, stream),
                    )
                    given[k].append(x)
                _call(cudart, cudart.cudaStreamSynchronize(stream))
            state = {s: [x.astype(np.float32) for x in given[f"{s}_out"]] for s in spec.states}
            kept.append(np.stack([x[0] for x in state[spec.check_state]]))
            if "logits" in given:
                answers.append(np.stack([_answer(x, spec.classes_axis) for x in given["logits"]]))
            ms.append(float(np.median(times)))
            feed.update(state)
    finally:
        for p in pointers.values():
            cudart.cudaFree(p)
        cudart.cudaStreamDestroy(stream)
    return kept, answers, ms


def gpu_energy(
    spec: Spec,
    build: str | Path,
    inputs: dict[str, np.ndarray],
    precision: str | None = None,
    engine: str | Path | None = None,
    iterations: int = 10000,
) -> EnergyRun:
    """Run ``iterations`` iterations of ``build`` at batch size 1 on this GPU, 3 times, and
    give the energy of one iteration.

    The hidden state stays on the GPU: each iteration takes the state that the iteration before
    it gave. After ``spec.limit`` iterations (16 when the spec has no limit) the run starts the
    next input from its start state, as a run of the model to its limit does. The run waits for
    the GPU only there. 10 s of the same work come before the first repeat. The engine file goes
    to ``<build stem>_<precision>.engine`` in the current folder, with its record beside it.

    Parameters
    ----------
    spec : Spec
        The looped model.
    build : str | Path
        The ONNX graph of one iteration.
    inputs : dict[str, np.ndarray]
        One array for each task input, with the N inputs on axis 0. The run goes through them in
        turn.
    precision : str | None
        ``fp32``, ``fp16`` or ``int8``, as for ``gpu_run``. Give it or ``engine``.
    engine : str | Path | None
        An engine file to run in place of a build.
    iterations : int
        The iterations in each repeat, at least 1.

    Returns
    -------
    EnergyRun
        The energy, time and mean power of one iteration in each repeat.

    Raises
    ------
    ImportError
        If ``tensorrt``, ``cuda-python`` or ``nvidia-ml-py`` is not installed.
    ValueError
        As for ``gpu_run``, or if ``iterations`` is below 1.
    RuntimeError
        If TensorRT does not build or load the engine, a CUDA call fails, or NVML does not find
        the GPU or has no energy counter for it.
    """
    if iterations < 1:
        raise ValueError(f"The energy run needs at least 1 iteration, not {iterations}.")
    trt, cudart = _modules()
    nvml = _nvml()
    build = Path(build)
    graph = _graph(build, precision, engine)
    spec, feed, n = _first_feed(spec, build, inputs)
    gpu = _gpu_name(cudart)
    trt_logger = trt.Logger(trt.Logger.WARNING)
    if engine is not None:
        engine = Path(engine)
    else:
        engine = Path(f"{build.stem}_{precision}.engine")
        record = engine.with_name(f"{engine.name}.json")
        _engine_file(trt, trt_logger, build, graph, precision, gpu, engine, record)
    loaded = _load(trt, trt_logger, engine, gpu)
    handle = _nvml_handle(nvml, cudart)
    mj, ms, watts = _energy_loop(
        trt, cudart, nvml, handle, loaded, spec, feed, n, build, iterations
    )
    return EnergyRun(
        engine=engine,
        iterations=iterations,
        mj_per_iteration=tuple(mj),
        ms_per_iteration=tuple(ms),
        watts=tuple(watts),
        toolchain_version=str(trt.__version__),
        gpu=gpu,
    )


def _nvml() -> Any:
    """Return the ``pynvml`` module of ``nvidia-ml-py``, initialized.

    Raises
    ------
    ImportError
        If it is not installed.
    """
    try:
        import pynvml
    except ImportError as error:
        raise ImportError(f"The energy run needs nvidia-ml-py. {INSTALL}") from error
    pynvml.nvmlInit()
    return pynvml


def _nvml_handle(nvml: Any, cudart: Any) -> Any:
    """Return the NVML handle of the current CUDA device, found by its UUID.

    NVML numbers the GPUs of the machine, and CUDA only the visible ones, so the indices can
    differ.

    Raises
    ------
    RuntimeError
        If no NVML device has the UUID of the CUDA device.
    """
    props = _call(cudart, cudart.cudaGetDeviceProperties(_call(cudart, cudart.cudaGetDevice())))
    raw = props.uuid.bytes
    h = (raw.encode("latin-1") if isinstance(raw, str) else bytes(raw)).hex()
    uuid = f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"
    for i in range(nvml.nvmlDeviceGetCount()):
        handle = nvml.nvmlDeviceGetHandleByIndex(i)
        found = nvml.nvmlDeviceGetUUID(handle)
        if (found.decode() if isinstance(found, bytes) else found) == uuid:
            return handle
    raise RuntimeError(f"NVML has no GPU with the UUID {uuid} of the CUDA device.")


def _energy_loop(
    trt: Any,
    cudart: Any,
    nvml: Any,
    handle: Any,
    engine: Any,
    spec: Spec,
    feed: dict[str, list[np.ndarray]],
    n: int,
    build: Path,
    iterations: int,
) -> tuple[list[float], list[float], list[float]]:
    """Run the repeats and return the mJ and ms per iteration and the mean W of each.

    The inputs and start states of all N inputs go to the GPU once. Each state has two more
    buffers, which the iterations write in turn; no copy is made during a repeat.

    Raises
    ------
    ValueError
        If the engine takes an input that the feed does not give, or with another dtype or shape.
    RuntimeError
        If an execution of the engine fails.
    """
    context = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    ins = [k for k in names if engine.get_tensor_mode(k) == trt.TensorIOMode.INPUT]
    if missing := set(ins) - set(feed):
        raise ValueError(
            f"The engine of {build} takes the inputs {sorted(missing)}, which are not states or "
            f"task inputs of the spec: {sorted(feed)}."
        )
    for k in ins:
        if -1 in tuple(engine.get_tensor_shape(k)):  # an engine built with a batch range
            context.set_input_shape(k, feed[k][0].shape)
    dtypes = {k: np.dtype(trt.nptype(engine.get_tensor_dtype(k))) for k in names}
    shapes = {k: tuple(context.get_tensor_shape(k)) for k in names}
    for k in ins:
        a = feed[k][0]
        if a.dtype != dtypes[k] or a.shape != shapes[k]:
            raise ValueError(
                f"The engine of {build} takes {k!r} as {dtypes[k]} {shapes[k]}, but the feed "
                f"gives {a.dtype} {a.shape}."
            )
    h2d = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
    stream = _call(cudart, cudart.cudaStreamCreate())
    pointers: list[int] = []

    def alloc(nbytes: int) -> int:
        pointers.append(int(_call(cudart, cudart.cudaMalloc(nbytes))))
        return pointers[-1]

    limit = spec.limit or 16
    try:
        given: dict[str, list[int]] = {}  # the device copy of each input's array
        for k in ins:
            block = np.ascontiguousarray(np.stack(feed[k][:n]))
            base, size = alloc(block.nbytes), block.nbytes // n
            _call(
                cudart, cudart.cudaMemcpyAsync(base, block.ctypes.data, block.nbytes, h2d, stream)
            )
            given[k] = [base + i * size for i in range(n)]
        turn = {}  # the two buffers of each state
        for s in spec.states:
            size = int(np.prod(shapes[s])) * dtypes[s].itemsize
            turn[s] = [alloc(size), alloc(size)]
        for k in names:
            if k not in ins and k not in {f"{s}_out" for s in turn}:
                context.set_tensor_address(k, alloc(int(np.prod(shapes[k])) * dtypes[k].itemsize))
        _call(cudart, cudart.cudaStreamSynchronize(stream))
        done = [0]  # iterations run so far, over all repeats

        def run(count: int) -> None:
            for _ in range(count):
                i, it = divmod(done[0], limit)
                i %= n
                if it == 0:
                    _call(cudart, cudart.cudaStreamSynchronize(stream))
                    for k in ins:
                        if k not in turn:
                            context.set_tensor_address(k, given[k][i])
                for s, (a, b) in turn.items():
                    source = given[s][i] if it == 0 else (a, b)[it % 2]
                    context.set_tensor_address(s, source)
                    context.set_tensor_address(f"{s}_out", (a, b)[(it + 1) % 2])
                if not context.execute_async_v3(int(stream)):
                    raise RuntimeError(f"TensorRT failed to run the engine of {build}.")
                done[0] += 1
            _call(cudart, cudart.cudaStreamSynchronize(stream))

        start = time.perf_counter()
        run(limit)  # at least one input of warm-up
        while time.perf_counter() - start < WARMUP_S:
            run(limit)
        mj, ms, watts = [], [], []
        for _ in range(REPEATS):
            e0, t0 = nvml.nvmlDeviceGetTotalEnergyConsumption(handle), time.perf_counter()
            run(iterations)
            e1, t1 = nvml.nvmlDeviceGetTotalEnergyConsumption(handle), time.perf_counter()
            mj.append((e1 - e0) / iterations)
            ms.append((t1 - t0) * 1000 / iterations)
            watts.append((e1 - e0) / 1000 / (t1 - t0))
    finally:
        for p in pointers:
            cudart.cudaFree(p)
        cudart.cudaStreamDestroy(stream)
    return mj, ms, watts
