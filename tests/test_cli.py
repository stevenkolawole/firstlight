"""Tests of the command line: the check of a build against the host run, under ONNX Runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest

from firstlight.__main__ import main

EXAMPLE = Path(__file__).parents[1] / "examples/deepthinking_maze"


def tiny_case(tmp_path: Path) -> tuple[Path, Path]:
    """Write the tiny looped model, a build of it with Sub for Add, and three inputs."""
    from test_model import tiny_spec

    spec = tiny_spec(tmp_path)
    build = onnx.load(tmp_path / "step.onnx")
    build.graph.node[0].op_type = "Sub"
    onnx.save(build, tmp_path / "build.onnx")
    x = np.random.default_rng(0).normal(size=(3, 1, 4)).astype(np.float32)
    np.savez(tmp_path / "inputs.npz", x=x)
    return spec, tmp_path / "inputs.npz"


def test_check_fails_a_build_that_computes_another_function(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    code = main(["check", str(spec), str(tmp_path / "build.onnx"), "-i", str(inputs), "-t", "0.9"])
    out = capsys.readouterr().out
    assert code == 1
    assert out.startswith("fail") and "threshold 0.9000" in out and "margin -" in out


def test_check_passes_the_reference_graph_as_a_build(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    code = main(["check", str(spec), str(tmp_path / "step.onnx"), "-i", str(inputs), "-t", "0.9"])
    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("pass") and "cosine 1.0000" in out and "margin +0.1000" in out


def test_check_needs_a_threshold(tmp_path):
    spec, inputs = tiny_case(tmp_path)
    with pytest.raises(SystemExit) as stop:
        main(["check", str(spec), str(tmp_path / "step.onnx"), "-i", str(inputs)])
    assert stop.value.code == 2


def test_check_rejects_a_threshold_outside_the_range_of_a_cosine(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    with pytest.raises(SystemExit):
        main(["check", str(spec), str(tmp_path / "step.onnx"), "-i", str(inputs), "-t", "1.5"])
    assert "'1.5'" in capsys.readouterr().err


# The cosines after iteration 2 on the 10 example mazes (measured 2026-11-29, ONNX Runtime CPU).
EXAMPLE_CASES = [
    ("step.onnx", 0, 1.0),
    ("builds/w8a8_ort.onnx", 0, 0.9984),
    ("builds/w8a8_sym.onnx", 1, 0.0558),
]


@pytest.mark.skipif(not EXAMPLE.exists(), reason="the DeepThinking example is not on this machine")
@pytest.mark.parametrize(("build", "code", "score"), EXAMPLE_CASES)
def test_check_on_the_deepthinking_example(build, code, score, capfd):
    argv = ["check", str(EXAMPLE / "spec.json"), str(EXAMPLE / build)]
    assert main([*argv, "-i", str(EXAMPLE / "inputs.npz"), "-t", "0.8557"]) == code
    out, err = capfd.readouterr()
    assert err == ""
    assert "(iteration 2, 10 inputs)" in out
    assert float(out.split("cosine ")[1].split()[0]) == pytest.approx(score, abs=1e-3)
