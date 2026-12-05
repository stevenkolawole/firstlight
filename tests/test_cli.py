"""Tests of the command line: the check of a build against the host run, under ONNX Runtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest

from firstlight import Spec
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
    assert "Error:" not in captured.err  # the message only, without the class of the exception


TINY = Path(__file__).parents[1] / "examples/tiny_looped"
TINY_CASES = [("builds/fp16_weights.onnx", 0), ("builds/negated_weights.onnx", 1)]


@pytest.mark.parametrize(("build", "code"), TINY_CASES)
def test_check_on_the_tiny_example(build, code):
    argv = ["check", str(TINY / "spec.json"), str(TINY / build), "-i", str(TINY / "inputs.npz")]
    assert main([*argv, "-t", "0.8557"]) == code


def test_the_deepthinking_example_holds_a_solution_for_each_input():
    with np.load(EXAMPLE / "inputs.npz") as x, np.load(EXAMPLE / "answers.npz") as y:
        assert y["answers"].shape == (len(x["x"]), 72, 72)
        assert set(np.unique(y["answers"])) == {-1, 0, 1}


def spec_copy(folder: Path, tmp_path: Path) -> str:
    """Copy the spec of an example to tmp_path with absolute paths, as calibrate writes to it."""
    import json

    raw = json.loads((folder / "spec.json").read_text())
    raw["graph"], raw["start"] = str(folder / raw["graph"]), str(folder / raw["start"])
    (tmp_path / "spec.json").write_text(json.dumps(raw))
    return str(tmp_path / "spec.json")


def run(argv: list[str], capsys) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_check_with_no_threshold_gives_exit_code_2_and_the_calibrate_command(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    code, out, err = run(
        ["check", str(spec), str(tmp_path / "build.onnx"), "-i", str(inputs)], capsys
    )
    assert code == 2 and out == ""
    assert f"firstlight calibrate {spec} -i {inputs} BUILD" in err


def test_check_gives_iteration_one_and_the_lowest_input(tmp_path, capsys):
    import dataclasses

    from firstlight import Spec, cosine, host_run

    spec, inputs = tiny_case(tmp_path)
    x = {"x": np.load(inputs)["x"]}
    ref = host_run(dataclasses.replace(Spec.load(spec), limit=2), x)
    build = host_run(
        dataclasses.replace(Spec.load(spec), graph=tmp_path / "build.onnx", limit=2), x
    )
    first = cosine(build.states[0], ref.states[0])
    lowest = min(cosine(build.states[1][i : i + 1], ref.states[1][i : i + 1]) for i in range(3))
    argv = ["check", str(spec), str(tmp_path / "build.onnx"), "-i", str(inputs), "-t", "0.9"]
    _, out, _ = run(argv, capsys)
    assert f"iteration 1 cosine {first:.4f}" in out
    assert f"lowest input cosine {lowest:.4f}" in out


def test_check_with_answers_gives_the_accuracy_of_both_at_the_limit(tmp_path, capsys):
    from firstlight import Spec, host_run

    spec, inputs = tiny_case(tmp_path)
    x = {"x": np.load(inputs)["x"]}
    answers = host_run(Spec.load(spec), x).predictions[-1]
    build = host_run(dataclasses_replace(Spec.load(spec), tmp_path / "build.onnx"), x, answers)
    np.savez(tmp_path / "answers.npz", answers=answers)
    argv = ["check", str(spec), str(tmp_path / "build.onnx"), "-i", str(inputs), "-t", "0.9"]
    _, out, _ = run([*argv, "--answers", str(tmp_path / "answers.npz")], capsys)
    got = round(build.accuracy[-1] * 3)
    assert f"accuracy at iteration 8: reference 3 of 3, build {got} of 3" in out


def dataclasses_replace(spec, graph):
    import dataclasses

    return dataclasses.replace(spec, graph=graph)


def test_check_with_answers_names_the_missing_limit(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    spec.write_text(spec.read_text().replace('"limit": 8', '"classes_axis": -1'))
    np.savez(tmp_path / "answers.npz", answers=np.zeros(3, np.int64))
    argv = ["check", str(spec), str(tmp_path / "step.onnx"), "-i", str(inputs), "-t", "0.9"]
    code, _, err = run([*argv, "--answers", str(tmp_path / "answers.npz")], capsys)
    assert code == 2 and "'limit'" in err


def states_file(tmp_path: Path, spec: Path, inputs: Path, graph: Path) -> Path:
    import dataclasses

    from firstlight import Spec, host_run

    s = dataclasses.replace(Spec.load(spec), graph=graph, limit=2)
    ref = host_run(s, {"x": np.load(inputs)["x"]})
    np.savez(tmp_path / "states.npz", iteration_1=ref.states[0], iteration_2=ref.states[1])
    return tmp_path / "states.npz"


def test_check_with_states_from_a_device_does_not_run_the_build(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    states = states_file(tmp_path, spec, inputs, tmp_path / "build.onnx")
    argv = ["check", str(spec), str(tmp_path / "build.onnx"), "-i", str(inputs), "-t", "0.9"]
    _, ran, _ = run(argv, capsys)
    (tmp_path / "build.onnx").unlink()
    argv = ["check", str(spec), "--states", str(states), "-i", str(inputs), "-t", "0.9"]
    code, read, _ = run(argv, capsys)
    assert code == 1 and read.splitlines()[:2] == ran.splitlines()[:2]
    assert "output agreement not available" in read


def test_check_names_a_states_array_of_another_shape(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    np.savez(tmp_path / "states.npz", iteration_1=np.ones((3, 4)), iteration_2=np.ones((3, 5)))
    argv = ["check", str(spec), "--states", str(tmp_path / "states.npz"), "-i", str(inputs)]
    code, _, err = run([*argv, "-t", "0.9"], capsys)
    assert code == 2 and "'iteration_2'" in err and "(3, 5)" in err and "(3, 4)" in err


# Argument sets that the command must refuse, with exit code 2.
BAD_ARGUMENTS = [
    ["step.onnx", "--states", "states.npz"],
    [],
    ["--states", "states.npz", "--answers", "answers.npz"],
]


@pytest.mark.parametrize("extra", BAD_ARGUMENTS)
def test_check_needs_one_build_or_one_states_file_and_no_answers_with_states(extra, tmp_path):
    spec, inputs = tiny_case(tmp_path)
    with pytest.raises(SystemExit) as stop:
        main(
            [
                "check",
                str(spec),
                *[str(tmp_path / a) if "." in a else a for a in extra],
                "-i",
                str(inputs),
            ]
        )
    assert stop.value.code == 2


def test_calibrate_gives_each_cosine_and_the_lowest_as_the_threshold(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    states = states_file(tmp_path, spec, inputs, tmp_path / "build.onnx")
    builds = [str(tmp_path / "step.onnx"), str(tmp_path / "build.onnx")]
    code, out, _ = run(
        ["calibrate", str(spec), "-i", str(inputs), *builds, "--states", str(states)], capsys
    )
    lines = out.splitlines()
    assert code == 0 and len(lines) == 5
    scores = [float(line.split()[1]) for line in lines[:3]]
    assert scores[0] == pytest.approx(1.0, abs=1e-6) and scores[1] == scores[2] < 0.9
    assert lines[3].startswith(f"threshold {min(scores):.4f}")


def test_calibrate_gives_exit_code_2_on_a_missing_build(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    code, _, err = run(
        ["calibrate", str(spec), "-i", str(inputs), str(tmp_path / "no.onnx")], capsys
    )
    assert code == 2 and "no.onnx" in err


@pytest.mark.skipif(not EXAMPLE.exists(), reason="the DeepThinking example is not on this machine")
def test_calibrate_on_the_two_correct_deepthinking_builds(tmp_path, capsys):
    builds = [str(EXAMPLE / "step.onnx"), str(EXAMPLE / "builds/w8a8_ort.onnx")]
    argv = ["calibrate", spec_copy(EXAMPLE, tmp_path), "-i", str(EXAMPLE / "inputs.npz"), *builds]
    code, out, _ = run(argv, capsys)
    assert code == 0 and out.splitlines()[-2].startswith("threshold 0.9984")


def test_calibrate_does_not_warn_when_correct_builds_agree_on_every_position(tmp_path, capsys):
    builds = [str(EXAMPLE / "step.onnx")] * 2
    argv = ["calibrate", spec_copy(EXAMPLE, tmp_path), "-i", str(EXAMPLE / "inputs.npz"), *builds]
    code, out, err = run(argv, capsys)
    assert code == 0 and "agreement threshold 1.0000" in out
    assert "output agreements lie within" not in err


def test_calibrate_warns_when_the_lowest_output_agreement_is_low(tmp_path, capsys):
    builds = [str(EXAMPLE / "step.onnx"), str(EXAMPLE / "builds/w8a8_sym.onnx")]
    argv = ["calibrate", spec_copy(EXAMPLE, tmp_path), "-i", str(EXAMPLE / "inputs.npz"), *builds]
    code, _, err = run(argv, capsys)
    assert code == 0 and "the lowest output agreement, 0.17" in err


# Mazes solved of the 10 at iteration 300 (measured 2026-11-29; about 95 s for both runs).
SOLVED_CASES = [("builds/w8a8_sym.onnx", 0), ("builds/w8a8_ort.onnx", 10)]


@pytest.mark.slow
@pytest.mark.skipif(not EXAMPLE.exists(), reason="the DeepThinking example is not on this machine")
@pytest.mark.parametrize(("build", "solved"), SOLVED_CASES)
def test_check_with_answers_on_the_deepthinking_example(build, solved, capsys):
    argv = [
        "check",
        str(EXAMPLE / "spec.json"),
        str(EXAMPLE / build),
        "-i",
        str(EXAMPLE / "inputs.npz"),
    ]
    main([*argv, "-t", "0.8557", "--answers", str(EXAMPLE / "answers.npz")])
    out = capsys.readouterr().out
    assert f"accuracy at iteration 300: reference 10 of 10, build {solved} of 10" in out


def noisy_states(tmp_path: Path, spec: Path, inputs: Path, scales: list[float]) -> list[str]:
    """Write one states file for each scale: the reference states plus noise of that size."""
    import dataclasses

    from firstlight import Spec, host_run

    ref = host_run(dataclasses.replace(Spec.load(spec), limit=2), {"x": np.load(inputs)["x"]})
    rng, files = np.random.default_rng(3), []
    for k, scale in enumerate(scales):
        s = ref.states + scale * rng.normal(size=ref.states.shape)
        np.savez(tmp_path / f"s{k}.npz", iteration_1=s[0], iteration_2=s[1])
        files.append(str(tmp_path / f"s{k}.npz"))
    return files


def calibrate_run(tmp_path, capsys, scales):
    spec, inputs = tiny_case(tmp_path)
    files = noisy_states(tmp_path, spec, inputs, scales)
    return run(["calibrate", str(spec), "-i", str(inputs), "--states", *files], capsys)


def test_calibrate_warns_with_fewer_than_ten_builds(tmp_path, capsys):
    code, out, err = calibrate_run(tmp_path, capsys, [0.0, 0.3])
    assert code == 0 and "highest 1.0000" in out
    assert "only 2 builds" in err and "within" not in err


def test_calibrate_warns_when_the_cosines_lie_close_together(tmp_path, capsys):
    code, _, err = calibrate_run(tmp_path, capsys, [0.001 * k for k in range(10)])
    lines = err.splitlines()
    assert code == 0 and len(lines) == 1 and "fewer than" not in err
    assert "lie within 0.00" in lines[0] and "docs/reference.md#calibrate" in lines[0]


def test_calibrate_does_not_warn_on_ten_builds_that_spread(tmp_path, capsys):
    code, out, err = calibrate_run(tmp_path, capsys, [0.05 * k for k in range(10)])
    assert code == 0 and err == "" and "builds: 10;" in out


def test_calibrate_warns_when_a_build_is_far_from_fp32(tmp_path, capsys):
    code, out, err = calibrate_run(tmp_path, capsys, [0.05 * k for k in range(9)] + [5.0])
    low = out.splitlines()[-2].split("lowest ")[1].split(",")[0]
    assert code == 0 and f"lowest cosine, {low}, is below 0.5" in err and "--answers" in err
    assert "fewer than" not in err and "lie within" not in err


def test_the_threshold_that_calibrate_prints_passes_the_builds_it_came_from(tmp_path, capsys):
    build = str(TINY / "builds/fp16_weights.onnx")
    argv = [spec_copy(TINY, tmp_path), build, "-i", str(TINY / "inputs.npz")]
    _, out, _ = run(["calibrate", *argv], capsys)
    threshold = out.splitlines()[-2].split()[1]
    assert main(["check", *argv, "-t", threshold]) == 0


@pytest.mark.skipif(not EXAMPLE.exists(), reason="the DeepThinking example is not on this machine")
def test_the_answer_agreement_in_the_readme_replays():
    """The README's numbers: answers after iteration 2 that agree with the fp32 model's."""
    import dataclasses

    from firstlight import Spec, host_run

    spec = dataclasses.replace(Spec.load(EXAMPLE / "spec.json"), limit=2)
    x = {"x": np.load(EXAMPLE / "inputs.npz")["x"]}
    scored = np.load(EXAMPLE / "answers.npz")["answers"] >= 0
    ref = host_run(spec, x).predictions[1]
    got = []
    for build in ("builds/w8a8_sym.onnx", "builds/w8a8_ort.onnx"):
        same = host_run(dataclasses.replace(spec, graph=EXAMPLE / build), x).predictions[1] == ref
        got += [round(100 * same.mean(), 1), round(100 * same[scored].mean(), 1)]
    # The correct build's share moves by 0.1 point between CPUs (measured: 99.0 and 99.3 on the
    # README's CPU, 98.9 and 99.4 on GitHub's runners). Likely cause: cells near a class tie.
    assert got == pytest.approx([17.5, 27.3, 99.0, 99.3], abs=0.2)


def nan_build(tmp_path: Path) -> str:
    """A build that gives NaN: log(z + x) in place of tanh(z + x), with negative inputs."""
    build = onnx.load(tmp_path / "step.onnx")
    build.graph.node[1].op_type = "Log"
    onnx.save(build, tmp_path / "nan.onnx")
    return str(tmp_path / "nan.onnx")


# Each case lists the builds of a calibrate run, by role; the NaN build must be named.
NAN_ORDERS = [("good", "nan"), ("nan", "good")]


@pytest.mark.parametrize("order", NAN_ORDERS)
def test_calibrate_gives_exit_code_2_for_a_build_with_a_cosine_that_is_not_finite(
    order, tmp_path, capsys
):
    spec, inputs = tiny_case(tmp_path)
    paths = {"good": str(tmp_path / "step.onnx"), "nan": nan_build(tmp_path)}
    argv = ["calibrate", str(spec), "-i", str(inputs), *[paths[r] for r in order]]
    code, out, err = run(argv, capsys)
    assert code == 2 and "nan.onnx" in err and "threshold" not in out


def test_check_gives_exit_code_2_for_a_build_with_a_cosine_that_is_not_finite(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    argv = ["check", str(spec), nan_build(tmp_path), "-i", str(inputs), "-t", "0.9"]
    code, out, err = run(argv, capsys)
    assert code == 2 and out == "" and "nan.onnx" in err


def test_check_gives_exit_code_2_for_states_that_are_not_finite(tmp_path, capsys, recwarn):
    spec, inputs = tiny_case(tmp_path)
    states = np.full((3, 4), np.inf)
    np.savez(tmp_path / "bad_states.npz", iteration_1=states, iteration_2=states)
    argv = ["check", str(spec), "--states", str(tmp_path / "bad_states.npz"), "-i", str(inputs)]
    code, _, err = run([*argv, "-t", "0.9"], capsys)
    assert code == 2 and "bad_states.npz" in err
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def tiny_answers(tmp_path: Path, spec: Path, inputs: Path) -> str:
    """Write the reference's answers at the limit, so the reference solves every input."""
    from firstlight import Spec, host_run

    answers = host_run(Spec.load(spec), {"x": np.load(inputs)["x"]}).predictions[-1]
    np.savez(tmp_path / "answers.npz", answers=answers)
    return str(tmp_path / "answers.npz")


def test_calibrate_with_answers_sets_the_threshold_from_correct_builds_only(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    answers = tiny_answers(tmp_path, spec, inputs)
    builds = [str(tmp_path / "step.onnx"), str(tmp_path / "build.onnx")]
    argv = ["calibrate", str(spec), "-i", str(inputs), *builds, "--answers", answers]
    code, out, _ = run(argv, capsys)
    assert code == 0
    assert "accuracy 3 of 3  correct" in out and "accuracy 0 of 3  broken" in out
    assert f"left out  {builds[1]}  (broken: accuracy 0 of 3" in out
    assert out.splitlines()[-2].startswith("threshold ") and "builds: 1;" in out


def test_calibrate_with_answers_gives_exit_code_2_when_no_build_is_correct(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    answers = tiny_answers(tmp_path, spec, inputs)
    argv = ["calibrate", str(spec), "-i", str(inputs), str(tmp_path / "build.onnx")]
    code, out, err = run([*argv, "--answers", answers], capsys)
    assert code == 2 and "threshold" not in out and "build.onnx" in err


def test_calibrate_refuses_answers_with_states(tmp_path):
    spec, inputs = tiny_case(tmp_path)
    argv = ["calibrate", str(spec), "-i", str(inputs), "--states", "s.npz", "--answers", "a.npz"]
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2


@pytest.mark.slow
@pytest.mark.skipif(not EXAMPLE.exists(), reason="the DeepThinking example is not on this machine")
def test_calibrate_with_answers_on_the_deepthinking_example(tmp_path, capsys):
    builds = [
        str(EXAMPLE / b) for b in ("step.onnx", "builds/w8a8_ort.onnx", "builds/w8a8_sym.onnx")
    ]
    argv = ["calibrate", spec_copy(EXAMPLE, tmp_path), "-i", str(EXAMPLE / "inputs.npz"), *builds]
    code, out, _ = run([*argv, "--answers", str(EXAMPLE / "answers.npz")], capsys)
    assert code == 0 and f"left out  {builds[2]}  (broken: accuracy 0 of 10" in out
    assert out.splitlines()[-2].startswith("threshold 0.9984")


def head_case(tmp_path: Path, scale: list[float]) -> tuple[Path, Path, Path, str]:
    """The tiny model, a build whose head multiplies the logits by ``scale``, 4 one-hot inputs.

    The head comes after the check state, so the cosine of the build is 1. Input i has its
    largest value at position i, so the reference answers i.
    """
    from onnx import numpy_helper
    from test_model import tiny_spec

    spec = tiny_spec(tmp_path)
    build = onnx.load(tmp_path / "step.onnx")
    head = build.graph.node[2]
    head.op_type, head.input[:] = "Mul", [head.input[0], "scale"]
    build.graph.initializer.append(numpy_helper.from_array(np.array([scale], np.float32), "scale"))
    onnx.save(build, tmp_path / "head.onnx")
    np.savez(tmp_path / "inputs.npz", x=3 * np.eye(4, dtype=np.float32)[:, None])
    np.savez(tmp_path / "answers.npz", answers=np.arange(4))
    return spec, tmp_path / "head.onnx", tmp_path / "inputs.npz", str(tmp_path / "answers.npz")


def test_check_gives_the_output_agreement_beside_the_cosine(tmp_path, capsys):
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    code, out, _ = run(["check", str(spec), str(build), "-i", str(inputs), "-t", "0.9"], capsys)
    assert code == 0 and "cosine 1.0000" in out
    assert "output agreement 0.7500 (iteration 2, all positions)" in out


def test_check_fails_a_build_on_output_agreement_below_its_threshold(tmp_path, capsys):
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    argv = ["check", str(spec), str(build), "-i", str(inputs), "-t", "0.9", "--agreement", "0.9"]
    code, out, _ = run(argv, capsys)
    assert code == 1
    first = out.splitlines()[0]
    assert first.startswith("fail  cosine 1.0000") and first.endswith("fails on: output agreement")


def test_check_with_answers_fails_a_build_whose_accuracy_is_broken(tmp_path, capsys):
    spec, build, inputs, answers = head_case(tmp_path, [-1, -1, -1, -1])
    argv = ["check", str(spec), str(build), "-i", str(inputs), "-t", "0.9", "--answers", answers]
    code, out, _ = run(argv, capsys)
    assert code == 1 and out.splitlines()[0].endswith("fails on: accuracy")
    assert "build 0 of 4 (broken)" in out


def test_check_with_answers_says_degraded_and_keeps_the_cosine_verdict(tmp_path, capsys):
    spec, build, inputs, answers = head_case(tmp_path, [1, 1, 1, -1])
    argv = ["check", str(spec), str(build), "-i", str(inputs), "-t", "0.9", "--answers", answers]
    code, out, _ = run(argv, capsys)
    assert code == 0 and out.splitlines()[0].endswith("accuracy: degraded")
    assert "build 3 of 4 (degraded)" in out
    assert "output agreement 0.7500 (iteration 2, all positions)" in out


def test_check_says_output_agreement_is_not_available_without_logits(tmp_path, capsys):
    spec, inputs = tiny_case(tmp_path)
    for path in (tmp_path / "step.onnx", tmp_path / "build.onnx"):
        graph = onnx.load(path)
        keep = [o for o in graph.graph.output if o.name != "logits"]
        del graph.graph.output[:]
        graph.graph.output.extend(keep)
        onnx.save(graph, path)
    argv = ["check", str(spec), str(tmp_path / "build.onnx"), "-i", str(inputs), "-t", "0.9"]
    code, out, _ = run(argv, capsys)
    assert code == 1 and "output agreement not available" in out
    code, _, err = run([*argv, "--agreement", "0.9"], capsys)
    assert code == 2 and "'logits'" in err


def test_calibrate_gives_the_output_agreement_threshold(tmp_path, capsys):
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    argv = ["calibrate", str(spec), "-i", str(inputs), str(tmp_path / "step.onnx"), str(build)]
    code, out, err = run(argv, capsys)
    lines = out.splitlines()
    assert code == 0 and "agreement 0.7500" in lines[1]
    assert lines[-3].startswith("agreement threshold 0.7500")
    assert "output agreements lie within" not in err


def test_output_agreement_counts_the_same_positions_with_and_without_answers(tmp_path, capsys):
    spec, build, inputs, answers = head_case(tmp_path, [1, 1, 1, -1])
    # The build disagrees with the reference only on input 3, whose answer is not scored.
    np.savez(answers, answers=np.array([0, 1, 2, -1]))
    base = ["check", str(spec), str(build), "-i", str(inputs), "-t", "0.9"]
    _, with_answers, _ = run([*base, "--answers", answers], capsys)
    _, without, _ = run(base, capsys)
    line = next(x for x in without.splitlines() if x.startswith("output agreement"))
    assert line.split("(")[0] in with_answers


def test_calibrate_gives_the_check_command_with_both_thresholds(tmp_path, capsys):
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    argv = ["calibrate", str(spec), "-i", str(inputs), str(tmp_path / "step.onnx"), str(build)]
    code, out, _ = run(argv, capsys)
    command = out.splitlines()[-1].removeprefix("check with: ").split()
    assert code == 0 and command[:2] == ["firstlight", "check"]
    assert command[command.index("--agreement") + 1] == "0.7500"
    assert main(["check", command[2], str(build), *command[4:]]) == 0


def device_file(tmp_path: Path, spec: Path, build: Path, inputs: Path, iterations: int) -> str:
    """Write the states and the answers of a run of ``build`` as a device would give them."""
    import dataclasses

    from firstlight import Spec, host_run

    s = dataclasses.replace(Spec.load(spec), graph=build, limit=2)
    run_ = host_run(s, {"x": np.load(inputs)["x"]})
    path = tmp_path / "device.npz"
    np.savez(
        path,
        iteration_1=run_.states[0],
        iteration_2=run_.states[1],
        predictions=run_.predictions[:iterations],
    )
    return str(path)


def test_check_with_states_and_predictions_gives_and_applies_the_output_agreement(tmp_path, capsys):
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    states = device_file(tmp_path, spec, build, inputs, 2)
    argv = ["check", str(spec), "--states", states, "-i", str(inputs), "-t", "0.9"]
    code, out, _ = run([*argv, "--agreement", "0.9"], capsys)
    assert code == 1 and out.splitlines()[0].endswith("fails on: output agreement")
    assert "output agreement 0.7500 (iteration 2, all positions)" in out


def test_check_names_a_predictions_array_of_another_shape(tmp_path, capsys):
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    states = device_file(tmp_path, spec, build, inputs, 1)
    argv = ["check", str(spec), "--states", states, "-i", str(inputs), "-t", "0.9"]
    code, _, err = run(argv, capsys)
    assert code == 2 and "'predictions'" in err and "(1, 4)" in err


def test_calibrate_says_why_it_gives_no_agreement_threshold(tmp_path, capsys):
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    device = np.load(device_file(tmp_path, spec, build, inputs, 2))
    bare = tmp_path / "bare.npz"
    np.savez(bare, iteration_1=device["iteration_1"], iteration_2=device["iteration_2"])
    argv = ["calibrate", str(spec), str(build), "--states", str(bare), "-i", str(inputs)]
    code, out, err = run(argv, capsys)
    assert code == 0 and "--agreement" not in out
    assert "1 of the 2 correct builds give no answers" in err


def test_calibrate_writes_both_thresholds_and_check_applies_them_with_no_flags(tmp_path, capsys):
    spec, build, _, _ = head_case(tmp_path, [1, 1, 1, -1])
    code, _, _ = run(["calibrate", str(spec), str(tmp_path / "step.onnx")], capsys)
    assert code == 0 and set(Spec.load(spec).thresholds) == {
        "cosine",
        "agreement",
        "set_on",
        "toolchain",
        "version",
    }
    code, out, _ = run(["check", str(spec), str(build)], capsys)
    assert code == 1 and out.splitlines()[0].endswith("fails on: output agreement")


def test_with_t_check_does_not_take_the_agreement_threshold_of_the_spec(tmp_path, capsys):
    spec, build, _, _ = head_case(tmp_path, [1, 1, 1, -1])
    run(["calibrate", str(spec), str(tmp_path / "step.onnx")], capsys)
    code, out, _ = run(["check", str(spec), str(build), "-t", "0.5"], capsys)
    assert code == 0 and "output agreement 0.7500 (iteration 2, all positions)\n" in out
    assert "thresholds from" not in out


def test_calibrate_records_what_set_the_thresholds_and_check_names_it(tmp_path, capsys):
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    states = device_file(tmp_path, spec, tmp_path / "step.onnx", inputs, 2)
    step = str(tmp_path / "step.onnx")
    run(["calibrate", str(spec), step, "--states", states], capsys)
    assert Spec.load(spec).thresholds["set_on"] == [
        {"file": step, "how": "run"},
        {"file": states, "how": "states"},
    ]
    _, out, _ = run(["check", str(spec), str(build)], capsys)
    assert (
        out.splitlines()[-1] == f"thresholds from {spec}, set on: {step} (run), {states} (states)"
    )


def test_flags_override_the_thresholds_in_the_spec(tmp_path, capsys):
    spec, build, _, _ = head_case(tmp_path, [1, 1, 1, -1])
    run(["calibrate", str(spec), str(tmp_path / "step.onnx")], capsys)
    code, out, _ = run(["check", str(spec), str(build), "-t", "0.5", "--agreement", "0.5"], capsys)
    assert code == 0 and "threshold 0.5000" in out.splitlines()[0]


HRM = Path(__file__).parents[1] / "examples/hrm_maze_s25"


def hrm_graph_or_skip() -> None:
    """Get the graph of the S25 example: here, from the Hugging Face cache, or by an opt-in."""
    import importlib.util
    import os

    if (HRM / "step.onnx").exists():
        return
    hub = pytest.importorskip("huggingface_hub")
    spec = importlib.util.spec_from_file_location("fetch_graph", HRM / "fetch_graph.py")
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    cached = isinstance(hub.try_to_load_from_cache(fetch.REPO, fetch.FILE), str)
    if not cached and not os.environ.get("FIRSTLIGHT_DOWNLOAD_EXAMPLES"):
        pytest.skip("the S25 example graph is not here; set FIRSTLIGHT_DOWNLOAD_EXAMPLES=1")
    fetch.fetch()


def test_check_on_the_s25_maze_states_fails_at_the_phone_threshold(capsys):
    hrm_graph_or_skip()
    argv = ["check", str(HRM / "spec.json"), "--states", str(HRM / "s25_states.npz")]
    code, out, _ = run([*argv, "-t", "0.8207"], capsys)
    lines = out.splitlines()
    assert code == 1 and lines[0].endswith("fails on: cosine")
    assert lines[0].startswith("fail  cosine 0.7753")
    assert lines[2].startswith("output agreement 0.8998")


def recorded_states(tmp_path: Path, version: str) -> tuple[Path, str, Path]:
    """The head case and a states file of its build, recorded as made by QNN at ``version``."""
    spec, build, inputs, _ = head_case(tmp_path, [1, 1, 1, -1])
    path = device_file(tmp_path, spec, build, inputs, 2)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(path, **arrays, toolchain=np.array("qnn"), toolchain_version=np.array(version))
    return spec, path, inputs


def test_check_uses_the_default_of_a_matching_toolchain_version(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.45.0.260326154327")
    code, out, _ = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    lines = out.splitlines()
    assert code == 1 and "threshold 0.8207" in lines[0]
    assert lines[0].endswith("fails on: output agreement")  # 0.75 < 0.7998
    assert lines[-1].startswith(
        "threshold 0.8207, agreement threshold 0.7998: default for qnn 2.45.0"
    )


def test_check_names_a_toolchain_version_with_no_default(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.52.0.251127121327")
    code, out, err = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert code == 2 and out == ""
    assert "qnn 2.52.0.251127121327" in err and f"firstlight calibrate {spec}" in err


def test_the_thresholds_of_the_spec_come_before_the_default(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.45.0")
    _, out, _ = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert "default for qnn 2.45.0" in out
    run(["calibrate", str(spec), "--states", states, "-i", str(inputs)], capsys)
    _, out, _ = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert "default for" not in out and out.splitlines()[-1].startswith("thresholds from")


def test_t_comes_before_the_spec_and_the_default(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.45.0")
    argv = ["check", str(spec), "--states", states, "-i", str(inputs), "-t", "0.5"]
    _, out, _ = run(argv[:-2], capsys)
    assert "default for qnn 2.45.0" in out
    _, out, _ = run(argv, capsys)
    assert "default for" not in out
    run(["calibrate", str(spec), str(tmp_path / "step.onnx"), "-i", str(inputs)], capsys)
    code, out, _ = run(argv, capsys)
    assert code == 0 and "threshold 0.5000" in out.splitlines()[0]
    assert "default for" not in out and "thresholds from" not in out


def calibrated_on_qnn(tmp_path: Path, capsys, version: str):
    """Calibrate the head case on a states file recorded by QNN at ``version``."""
    spec, states, inputs = recorded_states(tmp_path, version)
    code, _, _ = run(["calibrate", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert code == 0
    return spec, states, inputs


def test_calibrate_records_the_toolchain_and_version_of_the_states(tmp_path, capsys):
    spec, _, _ = calibrated_on_qnn(tmp_path, capsys, "2.52.0.251127121327")
    thresholds = Spec.load(spec).thresholds
    assert (thresholds["toolchain"], thresholds["version"]) == ("qnn", "2.52.0.251127121327")


def test_check_applies_thresholds_to_states_of_the_same_toolchain_version(tmp_path, capsys):
    spec, states, inputs = calibrated_on_qnn(tmp_path, capsys, "2.52.0.251127121327")
    code, out, _ = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert code == 0 and out.splitlines()[-1].startswith("thresholds from")


def test_check_refuses_thresholds_set_on_another_toolchain_version(tmp_path, capsys):
    spec, states, inputs = calibrated_on_qnn(tmp_path, capsys, "2.52.0.251127121327")
    other = Path(states).with_name("other.npz")
    with np.load(states) as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(other, **{**arrays, "toolchain_version": np.array("2.45.0")})
    code, out, err = run(["check", str(spec), "--states", str(other), "-i", str(inputs)], capsys)
    assert code == 2 and out == ""
    assert "qnn 2.52.0.251127121327" in err and "qnn 2.45.0" in err


def test_t_skips_the_toolchain_check_of_the_thresholds(tmp_path, capsys):
    spec, states, inputs = calibrated_on_qnn(tmp_path, capsys, "2.52.0.251127121327")
    other = Path(states).with_name("other.npz")
    with np.load(states) as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(other, **{**arrays, "toolchain": np.array("tensorrt")})
    argv = ["check", str(spec), "--states", str(other), "-i", str(inputs), "-t", "0.5"]
    code, _, err = run(argv, capsys)
    assert code == 0 and err == ""


def test_thresholds_without_a_toolchain_are_applied_with_a_warning(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.52.0.251127121327")
    run(["calibrate", str(spec), str(tmp_path / "step.onnx"), "-i", str(inputs)], capsys)
    raw = json.loads(spec.read_text())
    del raw["thresholds"]["toolchain"], raw["thresholds"]["version"]
    spec.write_text(json.dumps(raw))
    code, _, err = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert code in (0, 1) and "do not record the toolchain" in err


def test_calibrate_refuses_states_of_different_toolchain_versions(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.52.0")
    other = Path(states).with_name("other.npz")
    with np.load(states) as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(other, **{**arrays, "toolchain_version": np.array("2.45.0")})
    argv = ["calibrate", str(spec), "--states", states, str(other), "-i", str(inputs)]
    code, _, err = run(argv, capsys)
    assert code == 2 and "different toolchain versions" in err


def test_calibrate_on_a_build_records_onnx_runtime(tmp_path, capsys):
    import onnxruntime

    spec, _, inputs = recorded_states(tmp_path, "2.51.0")
    run(["calibrate", str(spec), str(tmp_path / "step.onnx"), "-i", str(inputs)], capsys)
    thresholds = Spec.load(spec).thresholds
    assert (thresholds["toolchain"], thresholds["version"]) == (
        "onnxruntime",
        onnxruntime.__version__,
    )


def test_check_refuses_qnn_states_with_thresholds_set_under_onnx_runtime(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.51.0")
    run(["calibrate", str(spec), str(tmp_path / "step.onnx"), "-i", str(inputs)], capsys)
    code, out, err = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert code == 2 and out == ""
    assert "onnxruntime" in err and "qnn 2.51.0" in err


def test_check_refuses_a_build_with_thresholds_set_on_a_device(tmp_path, capsys):
    spec, _, inputs = calibrated_on_qnn(tmp_path, capsys, "2.51.0")
    build = tmp_path / "build.onnx"
    code, _, err = run(["check", str(spec), str(build), "-i", str(inputs)], capsys)
    assert code == 2 and "qnn 2.51.0" in err and "onnxruntime" in err


def test_calibrate_accepts_builds_of_one_release_with_different_build_stamps(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.51.0.260929181845")
    other = Path(states).with_name("other.npz")
    with np.load(states) as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(other, **{**arrays, "toolchain_version": np.array("2.51.0.261001000000")})
    argv = ["calibrate", str(spec), "--states", states, str(other), "-i", str(inputs)]
    code, _, _ = run(argv, capsys)
    assert code == 0 and Spec.load(spec).thresholds["version"] == "2.51.0"
    code, _, _ = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert code in (0, 1)


def test_the_default_notes_that_the_graph_is_not_one_of_the_papers(tmp_path, capsys):
    spec, states, inputs = recorded_states(tmp_path, "2.45.0")
    _, _, err = run(["check", str(spec), "--states", states, "-i", str(inputs)], capsys)
    assert "is not one of them" in err and "qnn 2.45.0" in err
