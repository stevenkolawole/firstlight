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


def bad_spec(tmp_path: Path) -> list[str]:
    spec, _ = tiny_case(tmp_path)
    spec.write_text(spec.read_text().replace('"limit"', '"limits"'))
    return [str(spec), str(tmp_path / "step.onnx")]


def missing_build(tmp_path: Path) -> list[str]:
    spec, _ = tiny_case(tmp_path)
    return [str(spec), str(tmp_path / "no_such_build.onnx")]


def build_without_state_out(tmp_path: Path) -> list[str]:
    from test_model import tiny_graph

    spec, _ = tiny_case(tmp_path)
    return [str(spec), str(tiny_graph(tmp_path / "build.onnx", out_name="z_next"))]


def build_that_runtime_cannot_load(tmp_path: Path) -> list[str]:
    spec, _ = tiny_case(tmp_path)
    build = onnx.load(tmp_path / "step.onnx")
    build.graph.node[0].op_type = "NoSuchOperator"
    onnx.save(build, tmp_path / "build.onnx")
    return [str(spec), str(tmp_path / "build.onnx")]


# Each case and a word that only its error message holds.
ERROR_CASES = [
    (bad_spec, "limits"),
    (missing_build, "no_such_build.onnx"),
    (build_without_state_out, "z_out"),
    (build_that_runtime_cannot_load, "NoSuchOperator"),
]


@pytest.mark.parametrize(("case", "word"), ERROR_CASES)
def test_check_gives_exit_code_2_and_the_cause_on_an_error(case, word, tmp_path, capsys):
    argv = ["check", *case(tmp_path), "-i", str(tmp_path / "inputs.npz"), "-t", "0.9"]
    assert main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ") and word in captured.err


TINY = Path(__file__).parents[1] / "examples/tiny_looped"
TINY_CASES = [("builds/fp16_weights.onnx", 0), ("builds/negated_weights.onnx", 1)]


@pytest.mark.parametrize(("build", "code"), TINY_CASES)
def test_check_on_the_tiny_example(build, code):
    argv = ["check", str(TINY / "spec.json"), str(TINY / build), "-i", str(TINY / "inputs.npz")]
    assert main([*argv, "-t", "0.8557"]) == code


def test_the_deepthinking_example_holds_a_solution_for_each_input():
    with np.load(EXAMPLE / "inputs.npz") as x, np.load(EXAMPLE / "labels.npz") as y:
        assert y["labels"].shape == (len(x["x"]), 72, 72)
        assert set(np.unique(y["labels"])) <= {0, 1}
