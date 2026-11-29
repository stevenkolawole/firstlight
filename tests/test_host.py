"""Tests of the fp32 host run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
import yaml
from onnx import TensorProto, helper

from firstlight import Spec, host_run

TARGETS = {
    t["id"]: t
    for t in yaml.safe_load((Path(__file__).parents[1] / "plan" / "targets.yaml").read_text())[
        "targets"
    ]
}
EDGE = Path.home() / "workspace/emnlp-26/EdgeTRM"
MAZE = EDGE / "edge/assets/maze"
MAZE_GRAPH = EDGE / "h1_exports_unused/maze/stepc_H1_op13.onnx"


def maze_spec(tmp_path: Path) -> tuple[Spec, dict[str, np.ndarray], np.ndarray]:
    init, mazes = np.load(MAZE / "init.npz"), np.load(MAZE / "puzzles_0_50.npz")
    seq = int(init["seq_len"]) + int(init["plen"])
    start = {k: np.broadcast_to(init[k + "0"], (1, seq, 512)).copy() for k in ("zH", "zL")}
    np.savez(tmp_path / "start.npz", z_H=start["zH"], z_L=start["zL"])
    spec = {
        "graph": str(MAZE_GRAPH),
        "states": ["z_H", "z_L"],
        "inputs": ["inputs", "puzzle_embedding"],
        "check_state": "z_H",
        "start": "start.npz",
        "halt": "q_halt",
        "limit": 8,
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    n = len(mazes["inputs"])
    inputs = {
        "inputs": mazes["inputs"][:, None],
        "puzzle_embedding": np.repeat(init["emb"][None], n, axis=0),
    }
    return Spec.load(tmp_path / "spec.json"), inputs, mazes["labels"]


needs_maze = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (MAZE.exists() and MAZE_GRAPH.exists()), reason="the Maze graph is not on this machine"
    ),
]


@pytest.fixture(scope="module")
def maze(tmp_path_factory):
    """Run the Maze host run once for every test in this module (about 2 minutes on a laptop).

    The graph is one high-level cycle, the paper's iteration. The limit is 8 iterations, the number
    that the research reference holds.
    """
    spec, inputs, answers = maze_spec(tmp_path_factory.mktemp("maze"))
    return host_run(spec, inputs, answers), answers


@needs_maze[0]
@needs_maze[1]
def test_maze_host_accuracy(maze):
    ref, answers = maze
    t = TARGETS["maze_host_accuracy"]
    assert len(answers) == 50
    assert ref.accuracy.shape == (8,)
    assert ref.accuracy[-1] == pytest.approx(t["value"], abs=1e-9)


@needs_maze[0]
@needs_maze[1]
def test_maze_host_run_reproduces_the_research_reference_call_by_call(maze):
    ref, _ = maze
    research = np.load(MAZE / "host_fp32.npz")
    np.testing.assert_array_equal(ref.predictions, research["preds"])
    np.testing.assert_allclose(ref.halt, research["q"], rtol=0, atol=1e-5)


@needs_maze[0]
@needs_maze[1]
def test_host_run_keeps_the_check_state_after_iterations_one_and_two(maze):
    ref, _ = maze
    assert ref.states.shape == (2, 50, 916, 512)
    assert ref.halt.shape == (8, 50)
    assert ref.predictions.shape == (8, 50, 900)


def test_host_run_names_a_missing_task_input(tmp_path):
    from test_model import tiny_spec

    spec = Spec.load(tiny_spec(tmp_path))
    with pytest.raises(ValueError, match=r"\['x'\]"):
        host_run(spec, {"y": np.zeros((3, 1, 4), np.float32)})


def test_host_run_on_the_tiny_model_matches_a_numpy_loop(tmp_path):
    from test_model import tiny_spec

    spec = Spec.load(tiny_spec(tmp_path))
    x = np.random.default_rng(0).normal(size=(3, 1, 4)).astype(np.float32)
    ref = host_run(spec, {"x": x})
    z = np.zeros((3, 1, 4), np.float32)
    for it in range(spec.limit):
        z = np.tanh(z + x)
        if it < 2:
            np.testing.assert_allclose(ref.states[it], z[:, 0], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ref.halt[it], z.sum(axis=(1, 2)), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(ref.predictions[-1], z.argmax(-1)[:, 0])


def test_host_run_rejects_inputs_with_different_counts(tmp_path):
    from test_model import tiny_graph, tiny_spec

    path = tiny_spec(tmp_path, inputs=["x", "y"])
    tiny_graph(tmp_path / "step.onnx", extra="y")
    x, y = np.zeros((3, 1, 4), np.float32), np.zeros((2, 1, 4), np.float32)
    with pytest.raises(ValueError, match=r"\{'x': 3, 'y': 2\}"):
        host_run(Spec.load(path), {"x": x, "y": y})


def test_host_run_rejects_answers_of_another_count(tmp_path):
    from test_model import tiny_spec

    x = np.zeros((3, 1, 4), np.float32)
    with pytest.raises(ValueError, match="2 answers for 3 inputs"):
        host_run(Spec.load(tiny_spec(tmp_path)), {"x": x}, np.zeros((2, 4)))


def test_host_run_rejects_a_limit_below_two(tmp_path):
    from test_model import tiny_spec

    with pytest.raises(ValueError, match="limit is 1"):
        host_run(Spec.load(tiny_spec(tmp_path, limit=1)), {"x": np.zeros((3, 1, 4), np.float32)})


def test_host_run_scores_an_answer_as_correct_only_when_every_position_matches(tmp_path):
    from test_model import tiny_spec

    x = np.array([[[3.0, 0, 0, 0]], [[0, 3.0, 0, 0]]], np.float32)
    ref = host_run(Spec.load(tiny_spec(tmp_path)), {"x": x}, np.array([0, 3]))
    assert ref.accuracy.tolist() == [0.5] * 8


def test_host_run_with_a_start_graph_and_no_halting_output(tmp_path):
    from test_model import start_graph, tiny_spec

    start_graph(tmp_path / "first.onnx")
    spec = Spec.load(tiny_spec(tmp_path, start="first.onnx", halt=None))
    x = np.random.default_rng(1).normal(size=(2, 1, 4)).astype(np.float32)
    ref = host_run(spec, {"x": x})
    np.testing.assert_allclose(ref.states[0], np.tanh(np.maximum(x, 0) + x)[:, 0], atol=1e-6)
    assert ref.halt is None and ref.accuracy is None


# Inputs with no batch axis: the per-input shape that the error must name for each case.
NO_BATCH_AXIS_CASES = [((3, 4), r"\(4,\)"), ((3,), r"\(\)")]


@pytest.mark.parametrize(("shape", "per_input"), NO_BATCH_AXIS_CASES)
def test_host_run_names_an_input_whose_shape_does_not_fit_the_graph(shape, per_input, tmp_path):
    from test_model import tiny_spec

    spec = Spec.load(tiny_spec(tmp_path))
    with pytest.raises(ValueError, match=rf"'x' has the shape {per_input} .*\[1, 4\]"):
        host_run(spec, {"x": np.zeros(shape, np.float32)})


def test_host_run_names_the_missing_limit(tmp_path):
    from test_model import tiny_spec

    spec = Spec.load(tiny_spec(tmp_path, drop=("limit",)))
    with pytest.raises(ValueError, match="'limit'"):
        host_run(spec, {"x": np.zeros((3, 1, 4), np.float32)})


def test_host_run_with_answers_names_missing_logits(tmp_path):
    from test_model import tiny_spec

    spec = Spec.load(tiny_spec(tmp_path, halt=None))
    graph = onnx.load(spec.graph)
    keep = [o for o in graph.graph.output if o.name == "z_out"]
    del graph.graph.output[:]
    graph.graph.output.extend(keep)
    onnx.save(graph, spec.graph)
    x = np.zeros((3, 1, 4), np.float32)
    assert host_run(spec, {"x": x}).predictions is None
    with pytest.raises(ValueError, match="'logits'"):
        host_run(spec, {"x": x}, np.zeros((3,), np.int64))


def test_host_run_takes_the_classes_from_classes_axis(tmp_path):
    """z_out = tanh(z + x) with z of shape (1, 2, 3); logits = z_out, classes on axis 1."""
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 2, 3])
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3])
    outs = [
        helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 2, 3]) for n in ("z_out", "logits")
    ]
    nodes = [
        helper.make_node("Add", ["z", "x"], ["s"]),
        helper.make_node("Tanh", ["s"], ["z_out"]),
        helper.make_node("Identity", ["z_out"], ["logits"]),
    ]
    g = helper.make_graph(nodes, "classes", [z, x], outs)
    onnx.save(
        helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8),
        tmp_path / "step.onnx",
    )
    np.savez(tmp_path / "start.npz", z=np.zeros((1, 2, 3), np.float32))
    spec = {
        "graph": "step.onnx",
        "states": ["z"],
        "inputs": ["x"],
        "check_state": "z",
        "start": "start.npz",
        "limit": 2,
        "classes_axis": 1,
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    xs = np.random.default_rng(2).normal(size=(4, 1, 2, 3)).astype(np.float32)
    answers = xs[:, 0].argmax(1)
    ref = host_run(Spec.load(tmp_path / "spec.json"), {"x": xs}, answers)
    assert ref.predictions.shape == (2, 4, 3)
    assert ref.accuracy.tolist() == [1.0, 1.0]


def test_host_run_does_not_score_a_position_whose_answer_is_negative(tmp_path):
    from test_model import tiny_spec

    x = np.array([[[3.0, 0, 0, 0]], [[0, 3.0, 0, 0]]], np.float32)
    ref = host_run(Spec.load(tiny_spec(tmp_path)), {"x": x}, np.array([0, -1]))
    assert ref.accuracy.tolist() == [1.0] * 8
