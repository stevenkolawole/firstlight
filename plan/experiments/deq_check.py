"""Measure whether the iteration-2 cosine check separates broken DEQ builds from correct ones.

Simulates builds in PyTorch on the CPU (no compile): each build is the fp32 DEQ with one fault applied to its
weights. For each build it records the cosine with the fp32 hidden state after every iteration and at the fixed
point, and the agreement of the answers with fp32. Run:

    OMP_NUM_THREADS=4 nice -n 15 python plan/experiments/deq_check.py --out results.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from firstlight.check import cosine

THRESHOLDS = {"phone": 0.8206705575659003, "gpu": 0.8557187052779881, "outsider -t": 0.9}
ITERS = 20  # the outsider's limit
FIXED_ITERS = 500  # iterations run to reach the fixed point


def label(share: float) -> str:
    """Return the paper's label for a build keeping ``share`` of fp32's performance.

    Performance is task accuracy after 20 iterations when labels exist (share = accuracy / fp32 accuracy),
    otherwise the share of answers after 20 iterations that match fp32.
    """
    return "correct" if share >= 0.95 else ("broken" if share < 0.5 else "degraded")


def outsider_weights(frob_scale: float, u_scale: float, d: int = 24, din: int = 12) -> dict:
    """Return the weights of the outsider's DEQ, built as in its wrap script (seed 0).

    ``W / W.norm(2)`` divides by the Frobenius norm, so ``frob_scale`` is not the spectral norm.
    """
    g = torch.Generator().manual_seed(0)
    W = torch.randn(d, d, generator=g)
    W = W / W.norm(2) * frob_scale
    U = torch.randn(d, din, generator=g) * u_scale
    b = torch.randn(d, generator=g) * 0.1
    H = torch.randn(5, d, generator=g) * 0.5
    return {"W": W, "U": U, "b": b, "H": H, "c": torch.zeros(5)}


def spectral_weights(rho: float, u_scale: float, seed: int, d: int = 24, din: int = 12) -> dict:
    """Return a toy DEQ whose W has spectral norm ``rho``."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(d, d, generator=g)
    W = W / torch.linalg.matrix_norm(W, 2) * rho
    U = torch.randn(d, din, generator=g) * u_scale
    b = torch.randn(d, generator=g) * 0.1
    H = torch.randn(5, d, generator=g) * 0.5
    return {"W": W, "U": U, "b": b, "H": H, "c": torch.zeros(5)}


def run(w: dict, x: torch.Tensor, iters: int) -> dict:
    """Iterate z <- tanh(W z + U x + b) from z = 0; return states, answers and the share of W in the update."""
    z = torch.zeros(len(x), w["W"].shape[0])
    inj = x @ w["U"].T + w["b"]
    states, answers, share = [], [], []
    for _ in range(iters):
        rec = z @ w["W"].T
        share.append(float((rec.norm(dim=1) / inj.norm(dim=1).clamp_min(1e-12)).mean()))
        z_new = torch.tanh(rec + inj)
        resid = float((z_new - z).norm(dim=1).max())
        z = z_new
        states.append(z)
        answers.append((z @ w["H"].T + w["c"]).argmax(1))
    return {"states": states, "answers": answers, "share": share, "resid": resid}


def fake_quant(t: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-tensor fake quantization to ``bits`` bits."""
    q = 2 ** (bits - 1) - 1
    if t.abs().max() == 0:
        return t.clone()
    s = t.abs().max() / q
    return (t / s).round().clamp(-q, q) * s


def builds(w: dict) -> dict:
    """Return the faulty builds of the weights ``w``, by name."""
    out = {"fp32": w}

    def edit(**kw):
        return {**w, **kw}

    out["negate W"] = edit(W=-w["W"])
    out["negate U"] = edit(U=-w["U"])
    out["zero W"] = edit(W=torch.zeros_like(w["W"]))
    out["zero U"] = edit(U=torch.zeros_like(w["U"]))
    out["int8 all weights"] = {k: fake_quant(v, 8) for k, v in w.items()}
    out["int4 all weights"] = {k: fake_quant(v, 4) for k, v in w.items()}
    g = torch.Generator().manual_seed(123)
    for name in ("W", "U"):
        noise = torch.randn(w[name].shape, generator=g)
        noise = noise / noise.norm() * w[name].norm()
        for eps in (0.1, 0.3, 1.0, 2.0):
            out[f"noise {name} x{eps}"] = edit(**{name: w[name] + eps * noise})
    return out


def measure(w: dict, x: torch.Tensor, y: torch.Tensor | None = None) -> dict:
    """Return, for each build of ``w``, the cosines, agreements and accuracy against the fp32 run."""
    ref = run(w, x, FIXED_ITERS)
    rows = {}
    for name, b in builds(w).items():
        r = run(b, x, FIXED_ITERS)
        cos = [cosine(r["states"][t].numpy(), ref["states"][t].numpy()) for t in range(ITERS)]
        agree = [float((r["answers"][t] == ref["answers"][t]).float().mean()) for t in range(ITERS)]
        row = {
            "cos": cos,
            "cos_fixed": cosine(r["states"][-1].numpy(), ref["states"][-1].numpy()),
            "agree": agree,
            "agree_fixed": float((r["answers"][-1] == ref["answers"][-1]).float().mean()),
            "resid_fixed": r["resid"],
            "share_W": r["share"][1],  # ||W z1|| / ||U x + b|| in the update that makes z2
        }
        if y is not None:
            row["acc_iter20"] = float((r["answers"][ITERS - 1] == y).float().mean())
            row["acc_fixed"] = float((r["answers"][-1] == y).float().mean())
        if y is None:
            row["label"] = label(agree[ITERS - 1])
        else:
            row["label"] = label(row["acc_iter20"] / rows["fp32"]["acc_iter20"] if "fp32" in rows else 1.0)
        rows[name] = row
    return rows


def teacher_task(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return inputs and labels from a teacher DEQ whose recurrence matters (spectral norm 0.95, weak input)."""
    t = spectral_weights(0.95, 0.3, seed=7)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 12, generator=g)
    r = run(t, x, FIXED_ITERS)
    return x, r["answers"][-1]


def train(x: torch.Tensor, y: torch.Tensor, seconds: float, d: int = 24) -> dict:
    """Train a DEQ through 20 unrolled iterations from z = 0 for ``seconds``; return its weights."""
    torch.manual_seed(0)
    p = {
        "W": torch.nn.Parameter(torch.randn(d, d) * 0.3 / d**0.5),
        "U": torch.nn.Parameter(torch.randn(d, 12) * 0.3),
        "b": torch.nn.Parameter(torch.zeros(d)),
        "H": torch.nn.Parameter(torch.randn(5, d) * 0.3),
        "c": torch.nn.Parameter(torch.zeros(5)),
    }
    opt = torch.optim.Adam(p.values(), lr=3e-3)
    start, step = time.time(), 0
    while time.time() - start < seconds:
        i = torch.randint(0, len(x), (256,))
        z = torch.zeros(256, d)
        for _ in range(ITERS):
            z = torch.tanh(z @ p["W"].T + x[i] @ p["U"].T + p["b"])
        loss = torch.nn.functional.cross_entropy(z @ p["H"].T + p["c"], y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
    print(f"trained {step} steps, last loss {loss.item():.4f}")
    return {k: v.detach().clone() for k, v in p.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-seconds", type=float, default=240)
    args = ap.parse_args()
    torch.set_num_threads(4)
    res = {}

    # The outsider's 10 inputs (seed 1), to reproduce its cosines at iteration 2.
    x10 = torch.randn(10, 1, 12, generator=torch.Generator().manual_seed(1))[:, 0]
    for name, fs, us in [("outsider deq (W/frob*0.8, U*0.5)", 0.8, 0.5), ("outsider deq2 (W/frob*0.95, U*0.2)", 0.95, 0.2)]:
        w = outsider_weights(fs, us)
        neg = run({**w, "W": -w["W"]}, x10, 2)["states"][1]
        ref = run(w, x10, 2)["states"][1]
        res[f"reproduce {name}"] = {
            "spectral_norm_W": float(torch.linalg.matrix_norm(w["W"], 2)),
            "cos_iter2_negW": cosine(neg.numpy(), ref.numpy()),
        }

    x = torch.randn(1000, 12, generator=torch.Generator().manual_seed(2))
    configs = {"outsider deq2": outsider_weights(0.95, 0.2), "outsider deq": outsider_weights(0.8, 0.5)}
    for rho in (0.95, 1.5, 3.0):
        for us in (0.2, 0.5):
            for seed in (1, 2, 3):
                configs[f"spectral {rho} U*{us} seed {seed}"] = spectral_weights(rho, us, seed)
    for name, w in configs.items():
        res[name] = {"spectral_norm_W": float(torch.linalg.matrix_norm(w["W"], 2)), "builds": measure(w, x)}
        print("done", name, flush=True)

    # Trained DEQ on a teacher task.
    xtr, ytr = teacher_task(20000, seed=10)
    xte, yte = teacher_task(2000, seed=11)
    print("teacher class counts", torch.bincount(ytr, minlength=5).tolist())
    w = train(xtr, ytr, args.train_seconds)
    res["trained"] = {
        "spectral_norm_W": float(torch.linalg.matrix_norm(w["W"], 2)),
        "class_counts_test": torch.bincount(yte, minlength=5).tolist(),
        "builds": measure(w, xte, yte),
    }
    with open(args.out, "w") as f:
        json.dump(res, f)
    print("wrote", args.out)
    for group in ("toys", "trained"):
        rows = [x for k, v in res.items() if "builds" in v and (k == "trained") == (group == "trained")
                for n, x in v["builds"].items() if n != "fp32"]
        for lab in ("correct", "degraded", "broken"):
            sel = [x["cos"][1] for x in rows if x["label"] == lab]
            if sel:
                print(f"{group} {lab}: {len(sel)} builds, iteration-2 cosine {min(sel):.3f} to {max(sel):.3f}, "
                      f"pass phone {sum(c >= THRESHOLDS['phone'] for c in sel)}, pass gpu {sum(c >= THRESHOLDS['gpu'] for c in sel)}")


if __name__ == "__main__":
    main()
