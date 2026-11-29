"""Export the models of non_looped_check.md, run the fp32 host reference, and run the builds on AI Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

N_EVAL, N_CALIB, SEQ = 50, 50, 128
OUTS = ["pred", "h_q1", "h_q2", "h_q3", "h_final"]
PRECISIONS = {"fp16": None, "w8a8": ("INT8", "INT8"), "w8a16": ("INT8", "INT16")}
DEVICES = ["Samsung Galaxy S21", "Samsung Galaxy S23", "Samsung Galaxy S24", "Samsung Galaxy S25"]
QAIRT = "2.51"
PHONE_THRESHOLD = 0.8206705575659003
# The lowest iteration-2 output agreement of a correct build in the paper's first phone set.
AGREEMENT_THRESHOLD = 4.444444444440254e-05
PROFILE = "acct2"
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
        return (self.m.forward_head(self.m.norm(x)).argmax(-1).to(torch.int32), *hs)


class Text(torch.nn.Module):
    """Wrap a Hugging Face model so that it returns its logits and four hidden states."""

    def __init__(self, name: str, causal: bool) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

        cls = AutoModelForCausalLM if causal else AutoModelForSequenceClassification
        # The legacy ONNX exporter of torch 2.14.1 cannot convert the fused attention call that SmolLM2 uses.
        self.m = cls.from_pretrained(name, dtype=torch.float32, attn_implementation="eager").eval()
        self.causal = causal
        self.taps = taps_of(self.m.config.num_hidden_layers)

    def forward(self, input_ids, attention_mask=None):
        o = self.m(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        return (o.logits.argmax(-1).to(torch.int32), *[o.hidden_states[i] for i in self.taps])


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


def accuracy(pred: np.ndarray, label: np.ndarray) -> float:
    """Return top-1 accuracy; for the language model, over every next-token position."""
    return float((pred == label).mean())


def prepare(name: str) -> None:
    """Write <name>.onnx, <name>_inputs.npz and <name>_host.npz (logits and tap states) under OUT."""
    import onnxruntime as ort

    OUT.mkdir(exist_ok=True)
    spec = MODELS[name]
    data = rows(name)
    np.savez(OUT / f"{name}_inputs.npz", **data)
    model = spec["build"]()
    example = tuple(torch.from_numpy(data[k][:1]) for k in spec["inputs"])
    torch.onnx.export(
        model, example, OUT / f"{name}.onnx", input_names=spec["inputs"], output_names=OUTS,
        opset_version=17, dynamo=False,
    )
    sess = ort.InferenceSession(str(OUT / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    got = [sess.run(None, {k: data[k][i : i + 1] for k in spec["inputs"]}) for i in range(N_EVAL)]
    host = {o: np.concatenate([g[j] for g in got]) for j, o in enumerate(OUTS)}
    np.savez(OUT / f"{name}_host.npz", **host)
    acc = accuracy(host["pred"], data["label"][:N_EVAL])
    rec = {"model": name, "taps": model.taps, "host_accuracy": acc, "n": N_EVAL,
           "shapes": {o: list(host[o].shape) for o in OUTS}}
    (OUT / f"{name}_host.json").write_text(json.dumps(rec))
    print(json.dumps(rec))


def advance(name: str) -> None:
    """Submit each AI Hub job whose inputs are ready, and download each finished inference output.

    Job ids are kept in <name>_jobs.json, so a second call continues where the first stopped. Writes
    <name>_<precision>_<device>.npz for each finished inference job, and prints one status line per job.
    """
    import qai_hub as hub

    c = hub.Client(profile=PROFILE)
    path = OUT / f"{name}_jobs.json"
    jobs = json.loads(path.read_text()) if path.exists() else {}
    data = np.load(OUT / f"{name}_inputs.npz")
    keys = MODELS[name]["inputs"]

    def split(lo: int, hi: int) -> dict[str, list[np.ndarray]]:
        return {k: [data[k][i : i + 1] for i in range(lo, hi)] for k in keys}

    def done(key: str):
        """Return the job behind `key` if it succeeded; print its state otherwise."""
        if key not in jobs:
            return None
        job = c.get_job(jobs[key])
        st = job.get_status()
        if not st.success:
            print(key, jobs[key], st.code, (st.message or "")[:200])
            return None
        return job

    if "model" not in jobs:
        jobs["model"] = c.upload_model(str(OUT / f"{name}.onnx"), name=f"{name}_fp32").model_id
    fp32 = c.get_model(jobs["model"])
    for prec, dtypes in PRECISIONS.items():
        source = fp32
        if dtypes:
            if f"quantize/{prec}" not in jobs:
                jobs[f"quantize/{prec}"] = c.submit_quantize_job(
                    model=fp32, calibration_data=split(N_EVAL, N_EVAL + N_CALIB),
                    weights_dtype=getattr(hub.QuantizeDtype, dtypes[0]),
                    activations_dtype=getattr(hub.QuantizeDtype, dtypes[1]), name=f"{name}_{prec}",
                ).job_id
            q = done(f"quantize/{prec}")
            if q is None:
                continue
            source = q.get_target_model()
        if f"compile/{prec}" not in jobs:
            opts = f"--target_runtime qnn_dlc --qairt_version {QAIRT}" + (" --quantize_io" if dtypes else "")
            jobs[f"compile/{prec}"] = c.submit_compile_job(
                model=source, device=hub.Device(DEVICES[0]), options=opts, name=f"{name}_{prec}"
            ).job_id
        comp = done(f"compile/{prec}")
        if comp is None:
            continue
        for dev in DEVICES:
            key = f"infer/{prec}/{dev}"
            if key not in jobs:
                jobs[key] = c.submit_inference_job(
                    model=comp.get_target_model(), device=hub.Device(dev), inputs=split(0, N_EVAL),
                    name=f"{name}_{prec}",
                ).job_id
            out = OUT / f"{name}_{prec}_{dev.split()[-1]}.npz"
            if not out.exists() and (job := done(key)) is not None:
                got = job.download_output_data()
                # qai-hub 0.59.0 returns a QNN build's outputs as output_0, output_1, ... in graph order.
                np.savez(out, **{o: np.concatenate(got.get(o, got.get(f"output_{i}"))) for i, o in enumerate(OUTS)})
                print(key, jobs[key], "saved")
        path.write_text(json.dumps(jobs, indent=1))
    path.write_text(json.dumps(jobs, indent=1))


def simulate(name: str) -> None:
    """Run AI Hub's quantized graphs of a model on the host and print their accuracy and final cosine."""
    import glob
    import zipfile

    import onnxruntime as ort
    import qai_hub as hub

    jobs = json.loads((OUT / f"{name}_jobs.json").read_text())
    data, host = np.load(OUT / f"{name}_inputs.npz"), np.load(OUT / f"{name}_host.npz")
    opts = ort.SessionOptions()
    # onnxruntime 1.23.2 fails to fuse SmolLM2's quantized layer norm into QLinearMul; run the graph unfused.
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    for prec, dtypes in PRECISIONS.items():
        if not dtypes:
            continue
        d = OUT / f"qdq_{name}_{prec}"
        if not d.exists():
            hub.Client(profile=PROFILE).get_job(jobs[f"quantize/{prec}"]).get_target_model().download(str(d))
            zipfile.ZipFile(f"{d}.onnx.zip").extractall(d)
        sess = ort.InferenceSession(glob.glob(f"{d}/*/model.onnx")[0], opts, providers=["CPUExecutionProvider"])
        keys = [i.name for i in sess.get_inputs()]
        got = [sess.run(None, {k: data[k][i : i + 1] for k in keys}) for i in range(N_EVAL)]
        pred = np.concatenate([g[0] for g in got]).reshape(host["pred"].shape)
        fin = np.concatenate([g[4] for g in got])
        acc = accuracy(pred, data["label"][:N_EVAL])
        print(f"{name} {prec} host-simulated accuracy {acc:.3f} final cosine {cosine(fin, host['h_final']):.4f}")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Return the cosine of two batches of states, flattened per input and averaged over inputs."""
    a, b = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    return float(((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).mean())


def auroc(pos: list[float], neg: list[float]) -> float | None:
    """Return the probability that a correct build scores above a broken one; None without both."""
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def score() -> None:
    """Label every build, apply the phone threshold, and write non_looped_check_scores.json under OUT."""
    rows = []
    for name in MODELS:
        host = np.load(OUT / f"{name}_host.npz")
        label = np.load(OUT / f"{name}_inputs.npz")["label"][:N_EVAL]
        host_acc = accuracy(host["pred"], label)
        jobs = json.loads((OUT / f"{name}_jobs.json").read_text())
        for prec in PRECISIONS:
            for dev in DEVICES:
                row = {"model": name, "precision": prec, "device": dev, "job": jobs.get(f"infer/{prec}/{dev}")}
                out = OUT / f"{name}_{prec}_{dev.split()[-1]}.npz"
                if not out.exists():
                    rows.append({**row, "status": "no record"})
                    continue
                z = np.load(out)
                acc = accuracy(z["pred"].reshape(host["pred"].shape), label)
                ratio = acc / host_acc
                rows.append({
                    **row, "status": "record", "accuracy": acc, "host_accuracy": host_acc,
                    "label": "correct" if ratio >= 0.95 else "broken" if ratio < 0.5 else "degraded",
                    "agreement": float((z["pred"].reshape(host["pred"].shape) == host["pred"]).mean()),
                    **{f"cos_{t}": cosine(z[t], host[t]) for t in OUTS[1:]},
                })
    rec = [r for r in rows if r["status"] == "record"]
    by = {k: [r for r in rec if r["label"] == k] for k in ("correct", "degraded", "broken")}
    summary = {
        "builds": len(rows), "records": len(rec), "no_record": len(rows) - len(rec),
        **{k: len(v) for k, v in by.items()},
        "threshold": PHONE_THRESHOLD,
        "check_broken_missed": sum(r["cos_h_final"] >= PHONE_THRESHOLD for r in by["broken"]),
        "check_correct_flagged": sum(r["cos_h_final"] < PHONE_THRESHOLD for r in by["correct"]),
        "agreement_threshold": AGREEMENT_THRESHOLD,
        "agreement_broken_missed": sum(r["agreement"] >= AGREEMENT_THRESHOLD for r in by["broken"]),
        "agreement_correct_flagged": sum(r["agreement"] < AGREEMENT_THRESHOLD for r in by["correct"]),
        "check_auroc": auroc([r["cos_h_final"] for r in by["correct"]], [r["cos_h_final"] for r in by["broken"]]),
        "agreement_auroc": auroc([r["agreement"] for r in by["correct"]], [r["agreement"] for r in by["broken"]]),
        "lowest_correct_cosine": {
            m: min((r["cos_h_final"] for r in by["correct"] if r["model"] == m), default=None) for m in MODELS
        },
    }
    (OUT / "non_looped_check_scores.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "advance", "simulate", "score"])
    p.add_argument("model", nargs="?", choices=list(MODELS))
    a = p.parse_args()
    if a.stage == "score":
        score()
    else:
        {"prepare": prepare, "advance": advance, "simulate": simulate}[a.stage](a.model)
