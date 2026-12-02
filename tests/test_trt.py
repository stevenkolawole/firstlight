"""Tests of the device run on TensorRT, with a fake tensorrt and a fake CUDA runtime on host.

The fake device memory is host memory at real addresses: the run copies with ``ctypes.memmove``,
so a wrong size, dtype or address fails here as it would on the GPU.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from firstlight.__main__ import main
from firstlight.trt import record_path

TINY = Path(__file__).parents[1] / "examples/tiny_looped"
SPEC, INPUTS = TINY / "spec.json", TINY / "inputs.npz"
OK = "cudaSuccess"


class FakeCudart(types.ModuleType):
    """The calls of cuda-python's runtime that the run makes. Memory is host memory."""

    cudaError_t = types.SimpleNamespace(cudaSuccess=OK)
    cudaMemcpyKind = types.SimpleNamespace(
        cudaMemcpyHostToDevice="h2d", cudaMemcpyDeviceToHost="d2h"
    )

    def __init__(self) -> None:
        super().__init__("cuda.bindings.runtime")
        self.blocks: dict[int, ctypes.Array] = {}
        self.gpu = "NVIDIA L40S"

    def cudaGetDevice(self):
        return OK, 0

    def cudaGetDeviceProperties(self, device):
        uuid = types.SimpleNamespace(bytes=bytes(range(16)))
        return OK, types.SimpleNamespace(name=self.gpu.encode() + b"\x00" * 4, uuid=uuid)

    def cudaStreamCreate(self):
        return OK, 7

    def cudaStreamSynchronize(self, stream):
        return (OK,)

    def cudaStreamDestroy(self, stream):
        return (OK,)

    def cudaMalloc(self, size):
        block = ctypes.create_string_buffer(size)
        self.blocks[ctypes.addressof(block)] = block
        return OK, ctypes.addressof(block)

    def cudaFree(self, ptr):
        del self.blocks[ptr]
        return (OK,)

    def cudaMemcpyAsync(self, dst, src, size, kind, stream):
        device = dst if kind == "h2d" else src
        assert any(p <= device and device + size <= p + len(b) for p, b in self.blocks.items())
        ctypes.memmove(dst, src, size)
        return (OK,)


class FakeContext:
    def __init__(self, engine: FakeEngine) -> None:
        self.engine, self.addresses = engine, {}

    def get_tensor_shape(self, name):
        return self.engine.get_tensor_shape(name)

    def set_tensor_address(self, name, ptr):
        self.addresses[name] = ptr
        return True

    def execute_async_v3(self, stream):
        e = self.engine
        feed = {}
        for name in e.inputs:
            dtype, shape = np.dtype(e.dtypes[name]), e.shapes[name]
            raw = ctypes.string_at(self.addresses[name], dtype.itemsize * int(np.prod(shape)))
            feed[name] = np.frombuffer(raw, dtype).reshape(shape)
        e.trt.feeds.append(feed)
        for name, value in zip(e.outputs, e.session.run(e.outputs, feed)):
            value = np.ascontiguousarray(value, e.dtypes[name])
            ctypes.memmove(self.addresses[name], value.ctypes.data, value.nbytes)
        return True


class FakeEngine:
    """An engine that runs its ONNX graph in ONNX Runtime."""

    def __init__(self, trt: FakeTensorRT, graph: bytes) -> None:
        import onnxruntime as ort

        self.trt = trt
        self.session = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.session.get_inputs()]
        self.outputs = [o.name for o in self.session.get_outputs()]
        values = [*self.session.get_inputs(), *self.session.get_outputs()]
        self.shapes = {v.name: tuple(v.shape) for v in values}
        self.dtypes = {v.name: "float32" for v in values}
        self.dtypes.update(trt.dtypes)
        self.num_io_tensors = len(values)

    def get_tensor_name(self, i):
        return [*self.inputs, *self.outputs][i]

    def get_tensor_mode(self, name):
        return "input" if name in self.inputs else "output"

    def get_tensor_dtype(self, name):
        return self.dtypes[name]

    def get_tensor_shape(self, name):
        return self.shapes[name]

    def create_execution_context(self):
        return FakeContext(self)


class FakeTensorRT(types.ModuleType):
    """The calls of tensorrt that the run makes. An engine file holds the flags and the graph."""

    BuilderFlag = types.SimpleNamespace(FP16="FP16", INT8="INT8", TF32="TF32")
    TensorIOMode = types.SimpleNamespace(INPUT="input", OUTPUT="output")

    class Logger:
        WARNING = 2

        def __init__(self, severity):
            pass

    def __init__(self) -> None:
        super().__init__("tensorrt")
        self.__version__ = "10.13.3.9"
        self.builds: list[set[str]] = []
        self.feeds: list[dict] = []
        self.dtypes: dict[str, str] = {}
        trt = self

        class Builder:
            def __init__(self, logger):
                pass

            def create_network(self, flags):
                return types.SimpleNamespace(graph=None)

            def create_builder_config(self):
                config = types.SimpleNamespace(flags={"TF32"})
                config.set_flag = config.flags.add
                config.clear_flag = config.flags.discard
                return config

            def build_serialized_network(self, network, config):
                trt.builds.append(set(config.flags))
                head = json.dumps(sorted(config.flags)).encode()
                return len(head).to_bytes(4, "little") + head + network.graph

        class OnnxParser:
            num_errors = 0

            def __init__(self, network, logger):
                self.network = network

            def parse_from_file(self, path):
                self.network.graph = Path(path).read_bytes()
                return True

        class Runtime:
            def __init__(self, logger):
                pass

            def deserialize_cuda_engine(self, data):
                size = int.from_bytes(data[:4], "little")
                return FakeEngine(trt, bytes(data[4 + size :]))

        self.Builder, self.OnnxParser, self.Runtime = Builder, OnnxParser, Runtime

    def nptype(self, dtype):
        return np.dtype(dtype).type


@pytest.fixture
def gpu(monkeypatch):
    trt, cudart = FakeTensorRT(), FakeCudart()
    bindings = types.ModuleType("cuda.bindings")
    bindings.runtime = cudart
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setitem(sys.modules, "cuda", types.ModuleType("cuda"))
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", cudart)
    trt.cudart = cudart
    return trt


def run(tmp_path: Path, build: Path = TINY / "step.onnx", *extra: str) -> int:
    args = ["device", str(SPEC), str(build), "-i", str(INPUTS), "-o", str(tmp_path / "l40s.npz")]
    return main([*args, "--device", "L40S", "--toolchain", "tensorrt", *extra])


def check(tmp_path: Path) -> int:
    return main(["check", str(SPEC), "-i", str(INPUTS), "--states", str(tmp_path / "l40s.npz")])


def test_device_on_tensorrt_writes_states_that_pass_at_the_default_threshold(gpu, tmp_path, capsys):
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 0
    out = capsys.readouterr().out
    assert "tensorrt 10.13.3.9 on NVIDIA L40S" in out
    assert "iteration 1: " in out and "iteration 2: " in out
    assert gpu.builds == [{"FP16"}]  # TF32 off, as in the paper's builds
    with np.load(tmp_path / "l40s.npz") as z:
        assert str(z["toolchain"]) == "tensorrt" and str(z["toolchain_version"]) == "10.13.3.9"
        assert z["iteration_1"].shape == (10, 16) and z["predictions"].shape == (2, 10)
    assert check(tmp_path) == 0  # no -t: the default of TensorRT 10.13.3.9
    out = capsys.readouterr().out
    assert out.startswith("pass  cosine 1.0000  threshold 0.8557")
    assert "default for tensorrt 10.13.3.9" in out


def test_a_broken_build_on_tensorrt_fails_at_the_default_threshold(gpu, tmp_path, capsys):
    assert run(tmp_path, TINY / "builds/negated_weights.onnx", "--precision", "fp16") == 0
    assert check(tmp_path) == 1
    out = capsys.readouterr().out
    assert "fail  cosine -" in out and "fails on: cosine, output agreement" in out


def test_another_tensorrt_version_has_no_default_threshold(gpu, tmp_path, capsys):
    gpu.__version__ = "10.14.1.48"
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 0
    assert check(tmp_path) == 2
    assert "no default threshold for tensorrt 10.14.1.48" in capsys.readouterr().err


def test_device_on_tensorrt_gives_iteration_two_the_state_of_iteration_one(gpu, tmp_path):
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp32") == 0
    assert gpu.builds == [set()]
    first, second = gpu.feeds[:10], gpu.feeds[10:]
    with np.load(tmp_path / "l40s.npz") as z:
        for i in range(10):
            np.testing.assert_array_equal(second[i]["h"][0], z["iteration_1"][i])
            np.testing.assert_array_equal(first[i]["x"], second[i]["x"])
    assert not np.array_equal(first[0]["h"], second[0]["h"])


def test_a_rerun_uses_the_engine_file_and_another_build_is_refused(gpu, tmp_path, capsys):
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 0
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 0
    assert len(gpu.builds) == 1
    record = json.loads(record_path(tmp_path / "l40s.npz").read_text())
    assert record["gpu"] == "NVIDIA L40S" and record["toolchain_version"] == "10.13.3.9"
    assert record["precision"] == "fp16"
    assert run(tmp_path, TINY / "builds/negated_weights.onnx", "--precision", "fp16") == 2
    assert "build_sha256" in capsys.readouterr().err
    gpu.cudart.gpu = "NVIDIA L40S (other card)"
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 2
    assert "its gpu is 'NVIDIA L40S'" in capsys.readouterr().err
    assert len(gpu.builds) == 1


def test_device_on_tensorrt_runs_a_given_engine_file_and_builds_nothing(gpu, tmp_path, capsys):
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 0
    given = tmp_path / "given.engine"
    (tmp_path / "l40s.engine").rename(given)
    for name in ("l40s.npz", "l40s.engine.json"):
        (tmp_path / name).unlink()
    assert run(tmp_path, TINY / "step.onnx", "--engine", str(given)) == 0
    assert len(gpu.builds) == 1
    assert f"engine {given}  tensorrt" in capsys.readouterr().out
    assert check(tmp_path) == 0


def test_device_names_a_gpu_that_is_not_the_device(gpu, tmp_path, capsys):
    gpu.cudart.gpu = "NVIDIA L40"
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 2
    assert "The GPU is 'NVIDIA L40', not the device 'L40S'" in capsys.readouterr().err


def test_device_names_an_engine_input_of_another_dtype(gpu, tmp_path, capsys):
    gpu.dtypes = {"h": "float16"}
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 2
    assert "takes 'h' as float16 (1, 16), but the feed gives float32" in capsys.readouterr().err


def qdq_graph(tmp_path: Path) -> Path:
    """Return the tiny step with a QuantizeLinear and a DequantizeLinear on the input x."""
    model = onnx.load(TINY / "step.onnx")
    graph = model.graph
    for node in graph.node:
        node.input[:] = ["x_dq" if i == "x" else i for i in node.input]
    graph.initializer.extend(
        [
            helper.make_tensor("x_scale", TensorProto.FLOAT, [], [0.02]),
            helper.make_tensor("x_zero", TensorProto.INT8, [], [0]),
        ]
    )
    graph.node.insert(0, helper.make_node("QuantizeLinear", ["x", "x_scale", "x_zero"], ["x_q"]))
    graph.node.insert(
        1, helper.make_node("DequantizeLinear", ["x_q", "x_scale", "x_zero"], ["x_dq"])
    )
    onnx.checker.check_model(model)
    path = tmp_path / "w8_x.onnx"
    onnx.save(model, path)
    return path


def test_int8_builds_an_explicit_int8_graph_with_int8_and_fp16(gpu, tmp_path):
    assert run(tmp_path, qdq_graph(tmp_path), "--precision", "int8") == 0
    assert gpu.builds == [{"INT8", "FP16"}]


def test_int8_on_a_graph_with_no_quantize_nodes_is_refused(gpu, tmp_path, capsys):
    assert run(tmp_path, TINY / "step.onnx", "--precision", "int8") == 2
    assert "no QuantizeLinear node" in capsys.readouterr().err
    assert gpu.builds == []


FLAG_CASES = [
    (["--toolchain", "tensorrt"], "Give --precision or --engine"),
    (["--toolchain", "tensorrt", "--precision", "fp16", "--compile-job", "j1"], "--compile-job"),
    (["--toolchain", "qnn", "--precision", "fp16"], "--precision"),
    (["--toolchain", "qnn", "--engine", "a.engine"], "--engine"),
    (["--toolchain", "tensorrt", "--precision", "fp16", "--iterations", "16"], "--iterations"),
]


@pytest.mark.parametrize("flags,named", FLAG_CASES)
def test_device_names_flags_of_another_toolchain(flags, named, gpu, tmp_path, capsys):
    args = ["device", str(SPEC), str(TINY / "step.onnx"), "-o", str(tmp_path / "l40s.npz")]
    assert main([*args, "--device", "L40S", *flags]) == 2
    assert named in capsys.readouterr().err


def test_device_on_tensorrt_without_tensorrt_names_the_extra(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    assert run(tmp_path, TINY / "step.onnx", "--precision", "fp16") == 2
    assert "pip install 'firstlight[tensorrt]'" in capsys.readouterr().err


def test_firstlight_imports_without_tensorrt():
    code = "import sys; sys.modules['tensorrt'] = None; import firstlight, firstlight.__main__"
    subprocess.run([sys.executable, "-c", code], check=True)


UUID = "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f"
MJ = 300  # the fake card's energy of one execution


class FakeNvml(types.ModuleType):
    """The calls of nvidia-ml-py that the energy run makes. Each execution costs MJ millijoules."""

    def __init__(self, trt: FakeTensorRT) -> None:
        super().__init__("pynvml")
        self.trt, self.uuids = trt, ["GPU-other", UUID]

    def nvmlInit(self):
        pass

    def nvmlDeviceGetCount(self):
        return len(self.uuids)

    def nvmlDeviceGetHandleByIndex(self, i):
        return i

    def nvmlDeviceGetUUID(self, handle):
        return self.uuids[handle]

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        assert self.uuids[handle] == UUID
        return 5000 + MJ * len(self.trt.feeds)


@pytest.fixture
def nvml(gpu, monkeypatch, tmp_path):
    fake = FakeNvml(gpu)
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr("firstlight.trt.WARMUP_S", 0.0)
    monkeypatch.chdir(tmp_path)
    return fake


def energy(*extra: str) -> int:
    args = ["energy", str(SPEC), str(TINY / "step.onnx"), "-i", str(INPUTS), "-n", "7"]
    return main([*args, "--toolchain", "tensorrt", *extra])


def test_energy_gives_the_energy_of_one_iteration_in_3_repeats(nvml, tmp_path, capsys):
    assert energy("--precision", "fp16") == 0
    out = capsys.readouterr().out
    assert "engine step_fp16.engine  tensorrt 10.13.3.9 on NVIDIA L40S" in out
    for r in (1, 2, 3):
        assert f"repeat {r}: 300.00 mJ per iteration" in out
    assert "energy 300.00 mJ per iteration, median of 3 repeats (spread 300.00 to 300.00)" in out
    assert nvml.trt.builds == [{"FP16"}]
    assert (tmp_path / "step_fp16.engine").exists()
    assert json.loads((tmp_path / "step_fp16.engine.json").read_text())["precision"] == "fp16"
    assert len(nvml.trt.feeds) == 2 + 3 * 7  # one input of warm-up (limit 2), then the repeats


def test_energy_keeps_the_state_on_the_gpu_and_restarts_each_input_at_its_limit(nvml):
    import onnxruntime as ort

    assert energy("--precision", "fp32") == 0
    feeds = nvml.trt.feeds
    session = ort.InferenceSession(str(TINY / "step.onnx"), providers=["CPUExecutionProvider"])
    start = np.load(TINY / "start.npz")["h"]
    x = np.load(INPUTS)["x"]
    for j, feed in enumerate(feeds):
        i, it = divmod(j, 2)  # the tiny model's limit is 2
        np.testing.assert_array_equal(feed["x"], x[i % 10])
        if it == 0:
            np.testing.assert_array_equal(feed["h"], start)
        else:
            (want,) = session.run(["h_out"], feeds[j - 1])
            np.testing.assert_allclose(feed["h"], want, rtol=1e-6)


def test_energy_runs_a_given_engine_file_and_builds_nothing(nvml, tmp_path, capsys):
    assert energy("--precision", "fp16") == 0
    (tmp_path / "step_fp16.engine").rename(tmp_path / "given.engine")
    assert energy("--engine", "given.engine") == 0
    assert len(nvml.trt.builds) == 1
    assert "engine given.engine  tensorrt" in capsys.readouterr().out


@pytest.mark.parametrize("toolchain", ["qnn", "tflite", "onnxruntime"])
def test_energy_refuses_other_toolchains(toolchain, nvml, capsys):
    args = ["energy", str(SPEC), str(TINY / "step.onnx"), "--precision", "fp16"]
    assert main([*args, "--toolchain", toolchain]) == 2
    assert f"energy runs only with the toolchain tensorrt, not '{toolchain}'" in (
        capsys.readouterr().err
    )
    assert nvml.trt.builds == []


def test_energy_names_a_gpu_that_nvml_does_not_see(nvml, capsys):
    nvml.uuids = ["GPU-other"]
    assert energy("--precision", "fp16") == 2
    assert f"NVML has no GPU with the UUID {UUID}" in capsys.readouterr().err


def test_energy_without_nvml_names_the_extra(gpu, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    assert energy("--precision", "fp16") == 2
    assert "needs nvidia-ml-py. Install them with: pip install 'firstlight[tensorrt]'" in (
        capsys.readouterr().err
    )
