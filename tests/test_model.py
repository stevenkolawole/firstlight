"""Contract tests for the iteration graph and its spec."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from firstlight import Spec

PAPER_GRAPHS = Path.home() / "workspace/emnlp-26/EdgeTRM/h1_exports_unused"


def tiny_graph(path: Path, out_name: str = "z_out", out_dim: int = 4, extra: str = "") -> Path:
    """Write a looped model of one iteration: z_out = tanh(z + x), logits = z_out, q_halt = sum.

    With ``extra``, the graph also takes an unused task input of that name.
    """
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 4])
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    more = [helper.make_tensor_value_info(extra, TensorProto.FLOAT, [1, 4])] if extra else []
    zo = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, out_dim])
    lo = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])
    qh = helper.make_tensor_value_info("q_halt", TensorProto.FLOAT, [1])
    nodes = [
        helper.make_node("Add", ["z", "x"], ["s"]),
        helper.make_node("Tanh", ["s"], [out_name]),
        helper.make_node("Identity", [out_name], ["logits"]),
        helper.make_node("ReduceSum", [out_name], ["q_halt"], keepdims=0),
    ]
    g = helper.make_graph(nodes, "tiny", [z, x, *more], [zo, lo, qh])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), path)
    return path


def tiny_spec(tmp_path: Path, drop: tuple[str, ...] = (), **change) -> Path:
    tiny_graph(tmp_path / "step.onnx")
    np.savez(tmp_path / "start.npz", z=np.zeros((1, 4), np.float32))
    spec = {
        "graph": "step.onnx",
        "states": ["z"],
        "inputs": ["x"],
        "check_state": "z",
        "start": "start.npz",
        "halt": "q_halt",
        "limit": 8,
        **change,
    }
    spec = {k: v for k, v in spec.items() if k not in drop}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    return tmp_path / "spec.json"


def test_spec_loads_and_resolves_paths_next_to_the_spec(tmp_path):
    spec = Spec.load(tiny_spec(tmp_path))
    assert spec.graph == tmp_path / "step.onnx"
    assert spec.states == ("z",) and spec.check_state == "z" and spec.limit == 8
    spec.validate()


def test_spec_needs_only_the_five_keys_of_the_check(tmp_path):
    spec = Spec.load(tiny_spec(tmp_path, drop=("halt", "limit")))
    assert (spec.halt, spec.limit, spec.classes_axis) == (None, None, -1)
    spec.validate()


def test_validate_accepts_a_graph_with_no_logits(tmp_path):
    path = tiny_spec(tmp_path, drop=("halt",))
    graph = onnx.load(tmp_path / "step.onnx")
    keep = [o for o in graph.graph.output if o.name == "z_out"]
    del graph.graph.output[:]
    graph.graph.output.extend(keep)
    onnx.save(graph, tmp_path / "step.onnx")
    Spec.load(path).validate()


def test_spec_names_a_missing_key_of_the_check(tmp_path):
    with pytest.raises(ValueError, match=r"\['start'\]"):
        Spec.load(tiny_spec(tmp_path, drop=("start",)))


def test_validate_names_a_state_with_no_out_tensor(tmp_path):
    path = tiny_spec(tmp_path)
    tiny_graph(tmp_path / "step.onnx", out_name="z_next")
    with pytest.raises(ValueError, match="z_out"):
        Spec.load(path).validate()


def test_validate_rejects_an_out_tensor_of_another_shape(tmp_path):
    path = tiny_spec(tmp_path)
    tiny_graph(tmp_path / "step.onnx", out_dim=5)
    with pytest.raises(ValueError, match="shape"):
        Spec.load(path).validate()


def test_validate_rejects_a_check_state_that_is_not_a_state(tmp_path):
    with pytest.raises(ValueError, match="check_state"):
        Spec.load(tiny_spec(tmp_path, check_state="x")).validate()


def test_validate_rejects_a_missing_halt_output(tmp_path):
    with pytest.raises(ValueError, match="no output 'stop'"):
        Spec.load(tiny_spec(tmp_path, halt="stop")).validate()


def test_validate_rejects_a_start_without_every_state(tmp_path):
    path = tiny_spec(tmp_path)
    np.savez(tmp_path / "start.npz", other=np.zeros((1, 4), np.float32))
    with pytest.raises(ValueError, match="start"):
        Spec.load(path).validate()


def test_validate_rejects_a_start_array_of_another_shape(tmp_path):
    path = tiny_spec(tmp_path)
    np.savez(tmp_path / "start.npz", z=np.zeros((1, 5), np.float32))
    with pytest.raises(ValueError, match="start array"):
        Spec.load(path).validate()


def test_validate_does_not_compare_a_dimension_the_graph_does_not_fix(tmp_path):
    path = tiny_spec(tmp_path)
    m = onnx.load(tmp_path / "step.onnx")
    m.graph.output[0].type.tensor_type.shape.dim[1].dim_param = "n"
    onnx.save(m, tmp_path / "step.onnx")
    Spec.load(path).validate()


@pytest.mark.parametrize("limit", [0, 2.7, "8", True])
def test_spec_rejects_a_limit_that_is_not_a_whole_number_of_at_least_one(tmp_path, limit):
    with pytest.raises(ValueError, match="limit"):
        Spec.load(tiny_spec(tmp_path, limit=limit))


def test_validate_rejects_a_name_that_is_both_a_state_and_an_input(tmp_path):
    with pytest.raises(ValueError, match="repeat"):
        Spec.load(tiny_spec(tmp_path, inputs=["z"])).validate()


def start_graph(
    path: Path, out_name: str = "z", in_name: str = "x", in_dim: int = 4, out_dim: int = 4
):
    """Write a start graph: out_name = relu(in_name)."""
    x = helper.make_tensor_value_info(in_name, TensorProto.FLOAT, [1, in_dim])
    z = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, out_dim])
    g = helper.make_graph([helper.make_node("Relu", [in_name], [out_name])], "start", [x], [z])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), path)
    return path


def test_validate_accepts_a_start_graph_that_gives_each_tensor(tmp_path):
    start_graph(tmp_path / "first.onnx")
    Spec.load(tiny_spec(tmp_path, start="first.onnx")).validate()


def test_validate_names_a_tensor_the_start_graph_does_not_give(tmp_path):
    start_graph(tmp_path / "first.onnx", out_name="z0")
    with pytest.raises(ValueError, match="no output 'z'"):
        Spec.load(tiny_spec(tmp_path, start="first.onnx")).validate()


def test_validate_names_a_start_graph_input_that_is_not_a_task_input(tmp_path):
    start_graph(tmp_path / "first.onnx", in_name="y")
    with pytest.raises(ValueError, match=r"takes \['y'\]"):
        Spec.load(tiny_spec(tmp_path, start="first.onnx")).validate()


def test_validate_rejects_a_start_graph_input_of_another_shape(tmp_path):
    start_graph(tmp_path / "first.onnx", in_dim=5)
    with pytest.raises(ValueError, match=r"shape \[1, 5\]"):
        Spec.load(tiny_spec(tmp_path, start="first.onnx")).validate()


def test_validate_rejects_a_start_graph_output_of_another_shape(tmp_path):
    start_graph(tmp_path / "first.onnx", out_dim=6)
    with pytest.raises(ValueError, match=r"shape \[1, 6\]"):
        Spec.load(tiny_spec(tmp_path, start="first.onnx")).validate()


def test_spec_rejects_an_unknown_key(tmp_path):
    with pytest.raises(ValueError, match="color"):
        Spec.load(tiny_spec(tmp_path, color="red"))


@pytest.mark.skipif(
    not PAPER_GRAPHS.exists(), reason="the paper's exported graphs are not on this machine"
)
@pytest.mark.parametrize("model", ["sudoku_mlp", "sudoku_attn", "maze"])
def test_the_paper_trm_graphs_meet_the_contract(tmp_path, model):
    graph = PAPER_GRAPHS / model / "stepc_H1_op13.onnx"
    m = onnx.load(graph, load_external_data=False)
    shapes = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in m.graph.input}
    np.savez(tmp_path / "start.npz", **{k: np.zeros(shapes[k], np.float32) for k in ("z_H", "z_L")})
    spec = {
        "graph": str(graph),
        "states": ["z_H", "z_L"],
        "inputs": ["inputs", "puzzle_embedding"],
        "check_state": "z_H",
        "start": "start.npz",
        "halt": None,
        "limit": 48,
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    Spec.load(tmp_path / "spec.json").validate()


DT_GRAPHS = Path.home() / "workspace/emnlp-26/EdgeTRM/edge/assets/dt_mazes"
HRM_GRAPH = (
    Path.home() / "workspace/emnlp-26/EdgeTRM/edge/assets/hrm_sudoku/stepc_H2_op13_fold.onnx"
)


@pytest.mark.skipif(
    not DT_GRAPHS.exists(), reason="the DeepThinking graphs are not on this machine"
)
def test_the_paper_deepthinking_graphs_meet_the_contract_after_one_rename(tmp_path):
    first = onnx.load(DT_GRAPHS / "dt_proj_fold.onnx", load_external_data=False)
    for node in first.graph.node:
        node.output[:] = ["h" if o == "h0" else o for o in node.output]
    first.graph.output[0].name = "h"
    onnx.save(first, tmp_path / "first.onnx")
    spec = {
        "graph": str(DT_GRAPHS / "dt_step_fold.onnx"),
        "states": ["h"],
        "inputs": ["x"],
        "check_state": "h",
        "start": "first.onnx",
        "halt": None,
        "limit": 300,
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    Spec.load(tmp_path / "spec.json").validate()


@pytest.mark.skipif(not HRM_GRAPH.exists(), reason="the HRM graph is not on this machine")
def test_the_paper_hrm_graph_meets_the_contract(tmp_path):
    np.savez(
        tmp_path / "start.npz", **{k: np.zeros((1, 82, 512), np.float32) for k in ("z_H", "z_L")}
    )
    spec = {
        "graph": str(HRM_GRAPH),
        "states": ["z_H", "z_L"],
        "inputs": ["inputs", "puzzle_embedding"],
        "check_state": "z_H",
        "start": "start.npz",
        "halt": "q_halt",
        "limit": 32,
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    Spec.load(tmp_path / "spec.json").validate()


# Thresholds that the spec must refuse, each with the bad value that its message names.
BAD_THRESHOLDS = [
    ({"cosine": 1.5}, "1.5"),
    ({"agreement": 0.9}, "'agreement'"),
    ({"cosine": 0.9, "agreement": -0.1}, "-0.1"),
    ({"cosine": 0.9, "margin": 0.1}, "'margin'"),
]


@pytest.mark.parametrize(("thresholds", "word"), BAD_THRESHOLDS)
def test_spec_rejects_thresholds_out_of_range(thresholds, word, tmp_path):
    with pytest.raises(ValueError, match=word):
        Spec.load(tiny_spec(tmp_path, thresholds=thresholds))


def test_spec_loads_the_thresholds_of_calibrate(tmp_path):
    spec = Spec.load(tiny_spec(tmp_path, thresholds={"cosine": 0.9, "agreement": 0.8}))
    assert spec.thresholds == {"cosine": 0.9, "agreement": 0.8}
