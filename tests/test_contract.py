"""Tests of the export helper and of the reference file."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from firstlight import Reference, export, host_run
from firstlight.__main__ import main

torch = pytest.importorskip("torch")


class UniversalTransformer(torch.nn.Module):
    """A Universal Transformer encoder (Dehghani et al., ICLR 2019, section 2.1), from the paper.

    One iteration t: A = LayerNorm(H + P_t + SelfAttention(H + P_t)), then
    H_out = LayerNorm(A + Transition(A)). P_t adds a sinusoid of the position and of t. The
    halting of Adaptive Computation Time: each position adds sigmoid(w . H_out + b) to its sum,
    and the input halts when every sum reaches 1 - 0.01. H before iteration 1 is the embedding
    of the input tokens.
    """

    def __init__(self, vocab: int = 10, length: int = 6, width: int = 16, heads: int = 2) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, width)
        self.attention = torch.nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm1, self.norm2 = torch.nn.LayerNorm(width), torch.nn.LayerNorm(width)
        self.transition = torch.nn.Sequential(
            torch.nn.Linear(width, 4 * width), torch.nn.ReLU(), torch.nn.Linear(4 * width, width)
        )
        self.halting = torch.nn.Linear(width, 1)
        self.head = torch.nn.Linear(width, vocab)
        j = torch.arange(width // 2, dtype=torch.float32)
        self.register_buffer("frequency", 1.0 / 10000 ** (2 * j / width))
        self.register_buffer("position", torch.arange(length, dtype=torch.float32)[:, None])

    def sinusoid(self, value: torch.Tensor) -> torch.Tensor:
        angle = value * self.frequency
        return torch.stack([angle.sin(), angle.cos()], -1).flatten(-2)

    def start(self, inputs: dict) -> dict:
        h = self.embed(inputs["tokens"])
        return {"h": h, "t": torch.ones(1, 1), "halting": torch.zeros(h.shape[:2])}

    def iteration(self, state: dict, inputs: dict) -> dict:
        h, t = state["h"], state["t"]
        x = h + self.sinusoid(self.position) + self.sinusoid(t[:, :, None])
        a = self.norm1(x + self.attention(x, x, x, need_weights=False)[0])
        h_out = self.norm2(a + self.transition(a))
        halting = state["halting"] + torch.sigmoid(self.halting(h_out))[..., 0]
        return {
            "h": h_out,
            "t": t + 1,
            "halting": halting,
            "logits": self.head(h_out),
            "halted": halting.min(-1).values - (1 - 0.01),
        }


def tokens(n: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 10, size=(n, 1, 6))


def test_a_universal_transformer_is_exported_and_its_host_run_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = UniversalTransformer().eval()
    example = {"tokens": torch.as_tensor(tokens(1)[0])}
    spec = export(
        model.iteration, model.start(example), example, tmp_path, start=model.start,
        check_state="h", halt="halted", limit=6,
    )  # fmt: skip
    assert json.loads((tmp_path / "spec.json").read_text())["start"] == "start.onnx"
    xs = tokens(4)
    ref = host_run(spec, {"tokens": xs})
    with torch.no_grad():
        for i, x in enumerate(xs):
            inputs = {"tokens": torch.as_tensor(x)}
            state = model.start(inputs)
            for it in range(6):
                state = model.iteration(state, inputs)
                np.testing.assert_array_equal(
                    ref.predictions[it, i], state["logits"].argmax(-1)[0].numpy()
                )
                np.testing.assert_allclose(ref.halt[it, i], state["halted"].item(), atol=1e-5)
                if it < 2:
                    np.testing.assert_allclose(ref.states[it, i], state["h"][0], atol=1e-5)
    assert ref.halt.max() > 0, "the halting output must reach the halt within the limit"


W = torch.randn(4, 4, generator=torch.Generator().manual_seed(0)) * 0.5


def tanh_iteration(state, inputs):
    return {"z": torch.tanh(state["z"] @ W + inputs["x"]), "logits": state["z"]}


def test_export_writes_the_start_from_the_example_state(tmp_path):
    z = torch.full((1, 4), 0.5)
    spec = export(tanh_iteration, {"z": z}, {"x": torch.zeros(1, 4)}, tmp_path, limit=3)
    assert spec.check_state == "z" and spec.halt is None and spec.limit == 3
    np.testing.assert_array_equal(np.load(tmp_path / "start.npz")["z"], z.numpy())


def test_export_needs_check_state_when_the_hidden_state_has_two_tensors(tmp_path):
    state = {"a": torch.zeros(1, 4), "b": torch.zeros(1, 4)}
    with pytest.raises(ValueError, match=r"2 tensors \['a', 'b'\]"):
        export(lambda s, i: s, state, {"x": torch.zeros(1, 4)}, tmp_path)


def test_export_names_a_tensor_of_the_hidden_state_that_the_iteration_does_not_return(tmp_path):
    state = {"a": torch.zeros(1, 4), "b": torch.zeros(1, 4)}
    with pytest.raises(ValueError, match=r"\['b'\]"):
        export(
            lambda s, i: {"a": s["a"]}, state, {"x": torch.zeros(1, 4)}, tmp_path, check_state="a"
        )


def test_export_fails_when_the_graph_keeps_one_branch_of_a_python_if(tmp_path):
    def branching(state, inputs):
        z = state["z"]
        return {"z": z - 10 if float(z.sum()) > 1 else z * 4 + inputs["x"]}

    with pytest.raises(ValueError, match="after iteration 2 with a largest difference of 16"):
        export(branching, {"z": torch.full((1, 1), 0.5)}, {"x": torch.zeros(1, 1)}, tmp_path)


def saved(tmp_path):
    spec = export(
        tanh_iteration, {"z": torch.zeros(1, 4)}, {"x": torch.zeros(1, 4)}, tmp_path, limit=3
    )
    x = np.random.default_rng(0).normal(size=(5, 1, 4)).astype(np.float32)
    ref = host_run(spec, {"x": x}, np.zeros((5,), np.int64))
    ref.save(tmp_path / "reference.npz", spec)
    return spec, ref


def test_a_saved_reference_loads_back_unchanged(tmp_path):
    spec, ref = saved(tmp_path)
    back = Reference.load(tmp_path / "reference.npz", spec)
    for k in ("predictions", "accuracy", "states"):
        np.testing.assert_array_equal(getattr(back, k), getattr(ref, k))
    assert back.halt is None
    with np.load(tmp_path / "reference.npz", allow_pickle=False) as z:
        record = json.loads(str(z["record"]))
    assert record["schema"] == 1 and record["limit"] == 3 and record["inputs"] == 5
    assert {"firstlight_version", "onnxruntime_version", "graph_sha256"} <= set(record)


def test_loading_a_reference_of_another_schema_names_the_schema(tmp_path):
    spec, _ = saved(tmp_path)
    with np.load(tmp_path / "reference.npz") as z:
        arrays = dict(z)
    record = json.loads(str(arrays["record"])) | {"schema": 99}
    np.savez(tmp_path / "reference.npz", **(arrays | {"record": np.array(json.dumps(record))}))
    with pytest.raises(ValueError, match="schema 99"):
        Reference.load(tmp_path / "reference.npz", spec)


def test_loading_a_reference_with_another_graph_or_limit_fails(tmp_path):
    spec, _ = saved(tmp_path)
    other = export(
        lambda s, i: {"z": s["z"] + i["x"]}, {"z": torch.zeros(1, 4)}, {"x": torch.zeros(1, 4)},
        tmp_path / "other", limit=3,
    )  # fmt: skip
    with pytest.raises(ValueError, match="sha256"):
        Reference.load(tmp_path / "reference.npz", other)
    with pytest.raises(ValueError, match="the limit 3, but the spec gives 8"):
        Reference.load(tmp_path / "reference.npz", dataclasses.replace(spec, limit=8))


def test_check_saves_the_reference_that_it_compares_with(tmp_path):
    spec, _ = saved(tmp_path)
    x = np.ones((2, 1, 4), np.float32)
    np.savez(tmp_path / "inputs.npz", x=x)
    path = tmp_path / "saved.npz"
    args = ["check", str(tmp_path / "spec.json"), str(spec.graph), "-t", "0.9"]
    assert main([*args, "--save-reference", str(path)]) == 0
    # Without --answers, check runs the host for 2 iterations only.
    two = dataclasses.replace(spec, limit=2)
    np.testing.assert_array_equal(Reference.load(path, two).states, host_run(two, {"x": x}).states)
