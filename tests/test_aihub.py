"""Tests of the device run on Qualcomm AI Hub, with a fake qai_hub that runs the graph on host."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
from packaging.version import Version

from firstlight import Spec
from firstlight.__main__ import main
from firstlight.aihub import device_run, jobs_path

TINY = Path(__file__).parents[1] / "examples/tiny_looped"
SPEC, INPUTS = TINY / "spec.json", TINY / "inputs.npz"
SHAPES = {"h": ((1, 16), "float32"), "x": ((1, 8), "float32")}


class Tensor(NamedTuple):
    """The fields of qai_hub's TensorSpec that the device run reads."""

    name: str
    dtype: str
    scale: float | None = None
    zero_point: float | None = None


class FakeStatus:
    def __init__(self, success: bool, message: str = "") -> None:
        self.success, self.message = success, message


class FakeJob:
    def __init__(self, hub: FakeHub, job_id: str, outputs=None, fails=False) -> None:
        self.hub, self.job_id, self.outputs, self.fails = hub, job_id, outputs, fails

    def wait(self) -> FakeStatus:
        if self.job_id in self.hub.interrupt:
            self.hub.interrupt.remove(self.job_id)
            raise KeyboardInterrupt
        return FakeStatus(not self.fails, "device lost" if self.fails else "")

    def get_target_shapes(self):
        return self.hub.shapes

    def get_target_model(self) -> types.SimpleNamespace:
        hub = self.hub
        specs = {k: [Tensor(k, *v) for k, v in m.items()] for k, m in (("in", hub.in_spec),)}
        reported = hub.out_spec if hub.report_out_spec else {}
        outs = {"graph": [Tensor(k, *v) for k, v in reported.items()]}
        return types.SimpleNamespace(
            metadata=hub.metadata, input_spec={"graph": specs["in"]}, output_spec=outs
        )

    def download_output_data(self):
        return self.outputs

    def download_profile(self):
        return {"execution_summary": {"estimated_inference_time": 1234}}


class FakeHub(types.ModuleType):
    """The calls of qai_hub that the device run makes. Inference runs the graph in ONNX Runtime."""

    def __init__(self, names: str = "numbered") -> None:
        super().__init__("qai_hub")
        # qai_hub 0.59.0 gives its version as a packaging Version, which json cannot write.
        self.__version__ = Version("0.59.0")
        self.jobs: dict[str, FakeJob] = {}
        self.submits: list[str] = []
        self.feeds: list[dict] = []
        self.shapes = dict(SHAPES)
        self.names, self.interrupt, self.fail = names, set(), set()
        self.graph = None
        # name: (dtype, scale, zero point) of each tensor that the compiled model quantizes.
        self.in_spec: dict[str, tuple] = {}
        self.out_spec: dict[str, tuple] = {}
        self.report_out_spec = True
        self.metadata = {"ModelMetadataKey.QAIRT_SDK_VERSION": "2.51.0.260929181845"}

    def Device(self, name: str) -> str:
        return name

    def get_job(self, job_id: str) -> FakeJob:
        return self.jobs[job_id]

    def _add(self, kind: str, **kw) -> FakeJob:
        job_id = f"j{len(self.jobs)}"
        self.submits.append(kind)
        job = FakeJob(self, job_id, fails=len(self.submits) in self.fail, **kw)
        self.jobs[job_id] = job
        return job

    def submit_compile_job(self, model, device, options, name) -> FakeJob:
        self.graph = model
        return self._add("compile")

    def submit_inference_job(self, model, device, inputs, name) -> FakeJob:
        import onnxruntime as ort

        assert list(inputs) == list(self.shapes), "the feed must follow the target order"
        self.feeds.append(inputs)
        session = ort.InferenceSession(self.graph, providers=["CPUExecutionProvider"])
        names = [o.name for o in session.get_outputs()]
        n = len(next(iter(inputs.values())))

        def real(k, a):  # the device dequantizes an integer input with its spec
            if k not in self.in_spec:
                return a
            _, scale, zero = self.in_spec[k]
            return ((a.astype(np.float32) - zero) * scale).astype(np.float32)

        runs = [session.run(names, {k: real(k, v[i]) for k, v in inputs.items()}) for i in range(n)]
        keys = names if self.names == "onnx" else [f"output_{k}" for k in range(len(names))]
        outputs = {k: [r[j] for r in runs] for j, k in enumerate(keys)}
        for k, (dtype, scale, zero) in self.out_spec.items():
            info = np.iinfo(dtype)
            outputs[k] = [
                np.clip(np.round(a / scale) + zero, info.min, info.max).astype(dtype)
                for a in outputs[k]
            ]
        return self._add("inference", outputs=outputs)


@pytest.fixture
def hub(monkeypatch):
    fake = FakeHub()
    monkeypatch.setitem(sys.modules, "qai_hub", fake)
    return fake


def run(tmp_path: Path, build: Path = TINY / "step.onnx", toolchain: str = "qnn") -> int:
    out = tmp_path / "s25.npz"
    args = ["device", str(SPEC), str(build), "-i", str(INPUTS), "-o", str(out)]
    return main([*args, "--device", "Samsung Galaxy S25", "--toolchain", toolchain])


NAME_CASES = ["numbered", "onnx"]


@pytest.mark.parametrize("names", NAME_CASES)
def test_device_writes_the_states_that_check_reads(names, hub, tmp_path, capsys):
    hub.names = names
    assert run(tmp_path) == 0
    out = capsys.readouterr().out
    assert "iteration 1: 1.234 ms" in out and "iteration 2: 1.234 ms" in out
    code = main(["check", str(SPEC), "-i", str(INPUTS), "--states", str(tmp_path / "s25.npz")])
    assert code == 2  # no threshold
    code = main(
        ["check", str(SPEC), "-i", str(INPUTS), "--states", str(tmp_path / "s25.npz"), "-t", "0.99"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "cosine 1.0000" in out and "output agreement 1.0000" in out


def test_device_records_and_prints_the_qairt_version_of_the_compile_job(hub, tmp_path, capsys):
    assert run(tmp_path) == 0
    out = capsys.readouterr().out
    assert "compile job j0  qnn 2.51.0.260929181845 for Samsung Galaxy S25" in out
    assert "iteration 2: 1.234 ms on the device, qnn 2.51.0.260929181845" in out
    record = json.loads(jobs_path(tmp_path / "s25.npz").read_text())
    assert record["toolchain_version"] == "2.51.0.260929181845"


def test_a_rerun_with_changed_external_weights_does_not_use_the_jobs(hub, tmp_path, capsys):
    import onnx

    for name, source in (("a", "step.onnx"), ("b", "builds/negated_weights.onnx")):
        (tmp_path / name).mkdir()
        model = onnx.load(TINY / source)
        onnx.save(
            model,
            tmp_path / name / "step.onnx",
            save_as_external_data=True,
            location="step.onnx.data",
            size_threshold=0,
        )
    build = tmp_path / "a/step.onnx"
    assert run(tmp_path, build) == 0
    # Same graph file, other weights: only the external data file changes.
    assert build.read_bytes() == (tmp_path / "b/step.onnx").read_bytes()
    shutil.copy(tmp_path / "b/step.onnx.data", tmp_path / "a/step.onnx.data")
    assert run(tmp_path, build) == 2
    assert "build_sha256" in capsys.readouterr().err
    assert len(hub.submits) == 3


def test_a_qnn_compile_job_with_no_qairt_version_stops_with_its_id(hub, tmp_path, capsys):
    hub.metadata = {}
    assert run(tmp_path) == 2
    assert "QNN compile job j0 gives no QAIRT_SDK_VERSION" in capsys.readouterr().err


def test_device_names_a_compiled_input_that_the_spec_does_not_give(hub, tmp_path, capsys):
    hub.shapes = {**SHAPES, "mask": ((1, 4), "float32")}
    assert run(tmp_path) == 2
    err = capsys.readouterr().err
    assert "takes the input 'mask', which is not a state or a task input" in err
    assert "step.onnx" in err and "['h', 'x']" in err


# The grid of the Maze build's z_H on the S25 (compile jp1nk97kg): uint8, scale 0.0305, zero 127.
STEP = 0.03053959086537361


def test_device_quantizes_integer_inputs_and_dequantizes_integer_outputs(hub, tmp_path):
    from firstlight import host_run

    hub.shapes = {"h": ((1, 16), "uint8"), "x": ((1, 8), "float32")}
    hub.in_spec = {"h": ("uint8", STEP, 127.0)}
    hub.out_spec = {"output_0": ("uint8", STEP, 127.0)}
    assert run(tmp_path) == 0
    assert all(a.dtype == np.uint8 for feed in hub.feeds for a in feed["h"])
    # The start state is zero, so iteration 1 is fed the zero point.
    assert all((a == 127).all() for a in hub.feeds[0]["h"])
    with np.load(INPUTS) as z:
        reference = host_run(Spec.load(SPEC), dict(z)).states
    with np.load(tmp_path / "s25.npz") as z:
        assert z["iteration_1"].dtype == np.float32
        # Iteration 1: one rounding of the output. Iteration 2 adds the rounding of its input.
        np.testing.assert_allclose(z["iteration_1"], reference[0], atol=STEP / 2 + 1e-6)
        np.testing.assert_allclose(z["iteration_2"], reference[1], atol=2 * STEP)


def test_device_names_an_integer_input_with_no_scale(hub, tmp_path, capsys):
    hub.shapes = {"h": ((1, 16), "uint8"), "x": ((1, 8), "float32")}
    assert run(tmp_path) == 2
    assert "takes 'h' as uint8, but gives no scale and zero point" in capsys.readouterr().err


def test_device_uses_a_recorded_compile_job_in_place_of_a_compile(hub, tmp_path):
    hub.graph = str(TINY / "step.onnx")
    hub.jobs["jdone"] = FakeJob(hub, "jdone")
    with np.load(INPUTS) as z:
        result = device_run(
            Spec.load(SPEC),
            TINY / "step.onnx",
            "Samsung Galaxy S25",
            dict(z),
            tmp_path / "s.npz",
            compile_job="jdone",
        )
    assert hub.submits == ["inference", "inference"]
    assert result.job_ids[0] == "jdone"
    assert json.loads(result.jobs.read_text())["compile_job"] == "jdone"


def test_device_with_compile_job_runs_that_compiled_model(hub, tmp_path, capsys):
    hub.graph = str(TINY / "step.onnx")
    hub.jobs["jdone"] = FakeJob(hub, "jdone")
    out = tmp_path / "s25.npz"
    args = ["device", str(SPEC), str(TINY / "step.onnx"), "-i", str(INPUTS), "-o", str(out)]
    assert main([*args, "--device", "Samsung Galaxy S25", "--compile-job", "jdone"]) == 0
    assert hub.submits == ["inference", "inference"]
    assert "compile job jdone  qnn" in capsys.readouterr().out
    assert json.loads(jobs_path(out).read_text())["compile_job"] == "jdone"


def test_a_run_without_a_given_compile_job_records_none(hub, tmp_path):
    assert run(tmp_path) == 0
    assert json.loads(jobs_path(tmp_path / "s25.npz").read_text())["compile_job"] is None


def test_a_given_compile_job_that_failed_stops_the_run_and_compiles_nothing(hub, tmp_path):
    hub.jobs["jbad"] = FakeJob(hub, "jbad", fails=True)
    with np.load(INPUTS) as z, pytest.raises(RuntimeError, match="compile job jbad did not"):
        device_run(
            Spec.load(SPEC),
            TINY / "step.onnx",
            "Samsung Galaxy S25",
            dict(z),
            tmp_path / "s.npz",
            compile_job="jbad",
        )
    assert hub.submits == []


def test_an_integer_state_output_with_no_scale_is_named(hub, tmp_path, capsys):
    hub.out_spec = {"output_0": ("uint8", STEP, 127.0)}
    hub.report_out_spec = False  # the device gives uint8 codes, the model reports no scale
    assert run(tmp_path) == 2
    assert "state output 'h_out' as uint8, but the compiled model gives no scale" in (
        capsys.readouterr().err
    )


# Hand-computed: q = clip(round(x / scale) + zero point), and back x = (q - zero point) * scale.
QUANT_CASES = [
    # x, scale, zero point, dtype, q, x from q
    (
        [0.0, 0.1, -0.1, 10.0, -10.0],
        0.05,
        128.0,
        "uint8",
        [128, 130, 126, 255, 0],
        [0.0, 0.1, -0.1, 6.35, -6.4],
    ),
    ([0.1, -10.0, 0.26], 0.05, 0.0, "int8", [2, -128, 5], [0.1, -6.4, 0.25]),
    ([0.1, -10.0, 0.26], 0.05, None, "int8", [2, -128, 5], [0.1, -6.4, 0.25]),
]


@pytest.mark.parametrize("x,scale,zero,dtype,q,back", QUANT_CASES)
def test_quantize_and_dequantize_give_hand_computed_values(x, scale, zero, dtype, q, back):
    from firstlight.aihub import _dequantize, _quantize

    tensor = Tensor("t", dtype, scale, zero)
    got = _quantize(np.array(x, np.float32), tensor, "t", np.dtype(dtype))
    assert got.dtype == np.dtype(dtype) and got.tolist() == q
    again = _dequantize(got, tensor, "t", True)
    assert again.dtype == np.float32
    np.testing.assert_allclose(again, back, atol=1e-6)


def test_device_says_when_ai_hub_gives_no_toolchain_version(hub, tmp_path, capsys):
    hub.metadata = {}  # a TFLite compile job gives no metadata
    assert run(tmp_path, toolchain="tflite") == 0
    assert "tflite version not given by AI Hub" in capsys.readouterr().out
    assert json.loads(jobs_path(tmp_path / "s25.npz").read_text())["toolchain_version"] is None


def test_device_gives_iteration_two_the_state_of_iteration_one(hub, tmp_path):
    assert run(tmp_path) == 0
    first, second = hub.feeds
    returned = hub.jobs["j1"].outputs["output_0"]
    for got, want in zip(second["h"], returned):
        np.testing.assert_array_equal(got, want)
    assert not np.array_equal(first["h"][0], second["h"][0])
    with np.load(tmp_path / "s25.npz") as z:
        assert z["iteration_1"].shape == (10, 16) and z["predictions"].shape == (2, 10)
        np.testing.assert_allclose(z["iteration_1"], np.stack([h[0] for h in returned]), atol=0)


def test_a_rerun_after_an_interruption_starts_only_the_missing_jobs(hub, tmp_path):
    hub.interrupt.add("j1")  # the wait for iteration 1 stops, as with Ctrl-C
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path)
    record = json.loads(jobs_path(tmp_path / "s25.npz").read_text())
    assert record["compile"] == "j0" and record["iteration_1"] == "j1"
    assert run(tmp_path) == 0
    assert hub.submits == ["compile", "inference", "inference"]
    assert run(tmp_path) == 0
    assert len(hub.submits) == 3


def test_a_failed_job_starts_again_and_stays_in_the_record(hub, tmp_path, capsys):
    hub.fail.add(2)  # the second submit: iteration 1
    assert run(tmp_path) == 2
    assert "j1 (iteration_1) failed: device lost" in capsys.readouterr().err
    assert run(tmp_path) == 0
    record = json.loads(jobs_path(tmp_path / "s25.npz").read_text())
    assert record["failed"] == [{"name": "iteration_1", "job_id": "j1", "message": "device lost"}]
    assert record["iteration_1"] == "j2" and hub.submits.count("compile") == 1


def test_a_rerun_with_another_build_does_not_use_the_jobs(hub, tmp_path, capsys):
    assert run(tmp_path) == 0
    assert run(tmp_path, TINY / "builds/negated_weights.onnx") == 2
    err = capsys.readouterr().err
    assert "build_sha256" in err and "jobs of another run" in err
    assert len(hub.submits) == 3


def test_device_names_an_input_of_another_dtype(hub, tmp_path, capsys):
    hub.shapes = {"h": ((1, 16), "float32"), "x": ((1, 8), "int32")}
    assert run(tmp_path) == 2
    assert "'x' as int32" in capsys.readouterr().err


def test_device_names_outputs_that_the_build_does_not_give(hub, tmp_path):
    hub.names = "renamed"
    original = hub.submit_inference_job

    def renamed(**kw):
        job = original(**kw)
        job.outputs = {f"out{k}": v for k, v in enumerate(job.outputs.values())}
        return job

    hub.submit_inference_job = renamed
    spec = Spec.load(SPEC)
    with np.load(INPUTS) as z, pytest.raises(ValueError, match=r"\['out0', 'out1'\]"):
        device_run(spec, TINY / "step.onnx", "Samsung Galaxy S25", dict(z), tmp_path / "s.npz")


def test_device_names_an_unknown_toolchain(hub, tmp_path):
    with np.load(INPUTS) as z, pytest.raises(ValueError, match="'snpe'"):
        device_run(Spec.load(SPEC), TINY / "step.onnx", "S25", dict(z), tmp_path / "s.npz", "snpe")


def test_device_without_qai_hub_names_the_extra(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "qai_hub", None)
    assert run(tmp_path) == 2
    assert "pip install 'firstlight[aihub]'" in capsys.readouterr().err


def test_firstlight_imports_without_qai_hub():
    code = "import sys; sys.modules['qai_hub'] = None; import firstlight, firstlight.__main__"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_check_on_the_recorded_s25_states_of_the_tiny_example(capsys):
    states = TINY / "device/s25_qnn.npz"
    code = main(["check", str(SPEC), "-i", str(INPUTS), "--states", str(states), "-t", "0.8207"])
    out = capsys.readouterr().out.splitlines()
    assert code == 0
    assert out == [
        "pass  cosine 1.0000  threshold 0.8207  margin +0.1793  (iteration 2, 10 inputs)",
        "iteration 1 cosine 1.0000  lowest input cosine 0.9999 (iteration 2)",
        "output agreement 1.0000 (iteration 2, all positions)",
    ]


# The device run of the tiny example on AI Hub. Its job ids are in the repository, so the test
# downloads the outputs of finished jobs and starts no job.
DEVICE_RUNS = [("qnn", "s25_qnn"), ("tflite", "s25_tflite")]


@pytest.mark.aihub
@pytest.mark.skipif(os.environ.get("FIRSTLIGHT_AIHUB") != "1", reason="FIRSTLIGHT_AIHUB=1 not set")
@pytest.mark.parametrize("toolchain,name", DEVICE_RUNS)
def test_device_run_of_the_tiny_example_on_ai_hub(toolchain, name, tmp_path):
    kept = TINY / "device" / f"{name}.npz"
    if not jobs_path(kept).exists():
        pytest.skip(f"no job record {jobs_path(kept)}")
    shutil.copy(jobs_path(kept), jobs_path(tmp_path / kept.name))
    before = json.loads(jobs_path(kept).read_text())
    with np.load(INPUTS) as z:
        result = device_run(
            Spec.load(SPEC),
            TINY / "step.onnx",
            "Samsung Galaxy S25",
            dict(z),
            tmp_path / kept.name,
            toolchain,
        )
    after = json.loads(result.jobs.read_text())
    assert {k: after[k] for k in ("compile", "iteration_1", "iteration_2")} == {
        k: before[k] for k in ("compile", "iteration_1", "iteration_2")
    }
    with np.load(kept) as want, np.load(result.states) as got:
        for k in want.files:
            np.testing.assert_array_equal(got[k], want[k])


def test_device_reads_the_inputs_next_to_the_spec_without_i(hub, tmp_path, capsys):
    out = tmp_path / "s25.npz"
    argv = ["device", str(SPEC), str(TINY / "step.onnx"), "-o", str(out)]
    assert main([*argv, "--device", "Samsung Galaxy S25"]) == 0
    assert f"-i {INPUTS} --states" in capsys.readouterr().out


def test_device_runs_more_iterations_and_keeps_the_last_state(hub, tmp_path, capsys):
    out = tmp_path / "s25.npz"
    args = ["device", str(SPEC), str(TINY / "step.onnx"), "-i", str(INPUTS), "-o", str(out)]
    assert main([*args, "--device", "Samsung Galaxy S25", "--iterations", "4"]) == 0
    assert "iteration 4: 1.234 ms" in capsys.readouterr().out
    assert hub.submits == ["compile"] + ["inference"] * 4
    spec = Spec.load(SPEC)
    with np.load(INPUTS) as z:
        inputs = {k: z[k] for k in z.files}
    from firstlight import host_run

    reference = host_run(dataclasses.replace(spec, limit=4), inputs)
    last = hub.jobs["j4"].outputs["output_0"]
    with np.load(out) as z:
        np.testing.assert_array_equal(z["h"], np.stack(last))
        assert z["predictions"].shape == (4, 10)
        np.testing.assert_array_equal(z["predictions"], reference.predictions)
    # check still reads iterations 1 and 2 of the longer run.
    code = main(["check", str(SPEC), "-i", str(INPUTS), "--states", str(out), "-t", "0.99"])
    assert code == 0 and "output agreement 1.0000" in capsys.readouterr().out


def test_a_longer_run_uses_the_jobs_of_the_shorter_run(hub, tmp_path):
    assert run(tmp_path) == 0
    out = tmp_path / "s25.npz"
    spec = Spec.load(SPEC)
    with np.load(INPUTS) as z:
        inputs = {k: z[k] for k in z.files}
    device_run(spec, TINY / "step.onnx", "Samsung Galaxy S25", inputs, out, iterations=3)
    assert hub.submits == ["compile", "inference", "inference", "inference"]


def test_device_refuses_fewer_than_two_iterations(hub, tmp_path, capsys):
    out = tmp_path / "s25.npz"
    args = ["device", str(SPEC), str(TINY / "step.onnx"), "-i", str(INPUTS), "-o", str(out)]
    assert main([*args, "--device", "Samsung Galaxy S25", "--iterations", "1"]) == 2
    assert "at least 2 iterations, not 1" in capsys.readouterr().err
    assert hub.submits == []


def test_repair_continues_the_device_run_in_fp32(hub, tmp_path, capsys):
    out = tmp_path / "s25.npz"
    args = ["device", str(SPEC), str(TINY / "step.onnx"), "-i", str(INPUTS), "-o", str(out)]
    assert main([*args, "--device", "Samsung Galaxy S25", "--iterations", "3"]) == 0
    spec = Spec.load(SPEC)
    with np.load(INPUTS) as z:
        inputs = {k: z[k] for k in z.files}
    from firstlight import host_run

    reference = host_run(dataclasses.replace(spec, limit=5), inputs)
    # The answers are those of iteration 5, so only the second fp32 iteration gets all right.
    answers = reference.predictions[4]
    np.savez(tmp_path / "answers.npz", answers=answers)
    capsys.readouterr()
    code = main(
        [
            "repair",
            str(SPEC),
            "-i",
            str(INPUTS),
            "--states",
            str(out),
            "-k",
            "2",
            "--answers",
            str(tmp_path / "answers.npz"),
            "-o",
            str(tmp_path / "repaired.npz"),
        ]
    )
    text = capsys.readouterr().out
    assert code == 0
    assert "fp32 iteration 2: 10 of 10 correct" in text
    with np.load(tmp_path / "repaired.npz") as z:
        np.testing.assert_array_equal(z["predictions"], reference.predictions[3:5])


def test_repair_names_a_states_file_without_the_last_state(tmp_path, capsys):
    np.savez(tmp_path / "old.npz", iteration_1=np.zeros((10, 16)), iteration_2=np.zeros((10, 16)))
    code = main(
        [
            "repair",
            str(SPEC),
            "-i",
            str(INPUTS),
            "--states",
            str(tmp_path / "old.npz"),
            "-k",
            "2",
            "-o",
            str(tmp_path / "r.npz"),
        ]
    )
    assert code == 2
    assert "has no state ['h']" in capsys.readouterr().err
