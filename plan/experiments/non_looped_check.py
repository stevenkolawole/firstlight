"""Export the models of non_looped_check.md, fix their inputs, and run the fp32 host reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

N_EVAL, N_CALIB, SEQ = 50, 50, 128
OUT = Path(__file__).parent / "non_looped_check_work"


def taps_of(depth: int) -> list[int]:
    """Return four block indices, evenly spaced, that end at the last block."""
    return [depth * k // 4 for k in (1, 2, 3, 4)]


class Vision(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        import timm

        self.m = timm.create_model("deit_tiny_patch16_224.fb_in1k", pretrained=True).eval()
        self.taps = taps_of(len(self.m.blocks))

    def forward(self, image):
        x = self.m.patch_embed(image)
        x = self.m._pos_embed(x)
        x = self.m.norm_pre(self.m.patch_drop(x))
        hs = []
        for i, blk in enumerate(self.m.blocks, 1):
            x = blk(x)
            if i in self.taps:
                hs.append(x)
        return (self.m.forward_head(self.m.norm(x)), *hs)


class Text(torch.nn.Module):
    """Wrap a Hugging Face model; `mask` says whether the graph takes an attention mask."""

    def __init__(self, name: str, causal: bool) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

        cls = AutoModelForCausalLM if causal else AutoModelForSequenceClassification
        # The legacy ONNX exporter cannot convert the fused attention call that SmolLM2 uses.
        self.m = cls.from_pretrained(name, dtype=torch.float32, attn_implementation="eager").eval()
        self.causal = causal
        self.taps = taps_of(self.m.config.num_hidden_layers)

    def forward(self, input_ids, attention_mask=None):
        o = self.m(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        return (o.logits, *[o.hidden_states[i] for i in self.taps])


MODELS = {
    "deit_tiny": dict(build=Vision, inputs=["image"]),
    "smollm2_135m": dict(build=lambda: Text("HuggingFaceTB/SmolLM2-135M", True), inputs=["input_ids"]),
    "minilm_sst2": dict(
        build=lambda: Text("philschmid/MiniLM-L6-H384-uncased-sst2", False),
        inputs=["input_ids", "attention_mask"],
    ),
}


def rows(name: str) -> dict[str, np.ndarray]:
    """Return the first N_EVAL + N_CALIB validation inputs of a model's task, with labels."""
    from datasets import load_dataset

    n = N_EVAL + N_CALIB
    if name == "deit_tiny":
        import timm

        m = timm.create_model("deit_tiny_patch16_224.fb_in1k", pretrained=False)
        tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
        ds = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)
        xs, ys = [], []
        for r in ds.take(n):
            xs.append(tf(r["image"].convert("RGB")).numpy())
            ys.append(r["label"])
        return {"image": np.stack(xs).astype(np.float32), "label": np.array(ys)}
    from transformers import AutoTokenizer

    if name == "smollm2_135m":
        tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
        text = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
        ids = np.array(tok(text)["input_ids"][: n * (SEQ + 1)]).reshape(n, SEQ + 1)
        return {"input_ids": ids[:, :SEQ].astype(np.int32), "label": ids[:, 1:]}
    tok = AutoTokenizer.from_pretrained("philschmid/MiniLM-L6-H384-uncased-sst2")
    ds = load_dataset("nyu-mll/glue", "sst2", split="validation").select(range(n))
    enc = tok(list(ds["sentence"]), padding="max_length", truncation=True, max_length=SEQ, return_tensors="np")
    return {
        "input_ids": enc["input_ids"].astype(np.int32),
        "attention_mask": enc["attention_mask"].astype(np.int32),
        "label": np.array(ds["label"]),
    }


def accuracy(name: str, logits: np.ndarray, label: np.ndarray) -> float:
    """Return top-1 accuracy; for the language model, over every next-token position."""
    return float((logits.argmax(-1) == label).mean())


def prepare(name: str) -> None:
    """Write <name>.onnx, <name>_inputs.npz and <name>_host.npz (logits and tap states) under OUT."""
    import onnxruntime as ort

    OUT.mkdir(exist_ok=True)
    spec = MODELS[name]
    data = rows(name)
    np.savez(OUT / f"{name}_inputs.npz", **data)
    model = spec["build"]()
    example = tuple(torch.from_numpy(data[k][:1]) for k in spec["inputs"])
    outs = ["logits", "h_q1", "h_q2", "h_q3", "h_final"]
    torch.onnx.export(
        model, example, OUT / f"{name}.onnx", input_names=spec["inputs"], output_names=outs,
        opset_version=17, dynamo=False,
    )
    sess = ort.InferenceSession(str(OUT / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    got = [sess.run(None, {k: data[k][i : i + 1] for k in spec["inputs"]}) for i in range(N_EVAL)]
    host = {o: np.concatenate([g[j] for g in got]) for j, o in enumerate(outs)}
    np.savez(OUT / f"{name}_host.npz", **host)
    acc = accuracy(name, host["logits"], data["label"][:N_EVAL])
    rec = {"model": name, "taps": model.taps, "host_accuracy": acc, "n": N_EVAL,
           "shapes": {o: list(host[o].shape) for o in outs}}
    (OUT / f"{name}_host.json").write_text(json.dumps(rec))
    print(json.dumps(rec))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=list(MODELS))
    prepare(p.parse_args().model)
