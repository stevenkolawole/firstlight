"""qairt_251_threshold: does the QAIRT 2.45 threshold (cosine 0.8207, agreement 0.7998) still hold under QAIRT 2.51?

A research record, not a user path: it reads the research tree (~/workspace/emnlp-26/EdgeTRM). The paper's quantized
sources are the models uploaded to AI Hub for the paper's 2.45 compiles; each is compiled again from the same model
object with the same options, and only `--qairt_version` changes (2.45 or none -> 2.51). Each row then runs 8
iterations on the phone through `firstlight.aihub.device_run`, and the label is measured on the 2.51 build with the
paper's rule: device exact accuracy at iteration 8 / host fp32 exact accuracy at iteration 8, PASS >= 0.95,
FAIL < 0.5, else WARN.

    QAIHUB_CLIENT_INI=~/.qai_hub/acct2.ini python plan/experiments/qairt_251_threshold.py compile acct2 [SOURCE ...]
    QAIHUB_CLIENT_INI=~/.qai_hub/acct3.ini python plan/experiments/qairt_251_threshold.py compile acct3
    nice -n 15 taskset -c 0-3 python plan/experiments/qairt_251_threshold.py host TASK      # maze, sudoku_mlp, ...
    QAIHUB_CLIENT_INI=~/.qai_hub/<acct>.ini python plan/experiments/qairt_251_threshold.py device ROW [ITERATIONS]
    python plan/experiments/qairt_251_threshold.py score                                     # offline check + table

Run it with PYTHONPATH set to the repository. Device states go to qairt_251_threshold_work/ (not in git).
"""

import json
import sys
from pathlib import Path

import numpy as np

from firstlight import Spec, cosine, host_run

HERE = Path(__file__).parent
WORK = HERE / "qairt_251_threshold_work"
JOBS = HERE / "qairt_251_threshold.jobs.json"
EDGE = Path.home() / "workspace/emnlp-26/EdgeTRM"
CTL = EDGE / "results/devices/ctl"
QAIRT = "2.51"
ITER = 8
THRESHOLD = {"cosine": 0.8206705575659003, "agreement": 0.7997530864197531}  # firstlight.check.DEFAULTS["qnn"]
S24, S25 = "Samsung Galaxy S24", "Samsung Galaxy S25"

# The paper's 2.45 compile of each source: (task, precision) -> (account, compile job)
SOURCES = {
    "sudoku_mlp w8a16": ("acct2", "jgk2w1oyg"),
    "sudoku_mlp w8a8": ("acct2", "jgjr6917p"),
    "sudoku_attn w8a8": ("acct2", "j5qlxnz7p"),
    "maze w8a8": ("acct2", "jgly9doe5"),
    "maze w8a8rope16": ("acct2", "jgzlzmjz5"),
    "maze w8a8_nofuse2": ("acct2", "jp1n94e7g"),
    "maze fp32": ("acct3", "jgzllkxx5"),
}
# Each row: source, device, and the 2.45 chain it is compared with (EdgeTRM e3_gate_phi_step2.json, key
# task/prec/device/acct, and the dev_*.npz record whose predictions the offline check rescores).
ROWS = {
    "sudoku_mlp_w8a16_S25": ("sudoku_mlp w8a16", S25, "acct2", "dev_w8a16_Samsung_Galaxy_S25_acct2"),
    "maze_w8a8_S25": ("maze w8a8", S25, "acct2", "dev_w8a8_Samsung_Galaxy_S25_acct2"),
    "sudoku_mlp_w8a8_S24": ("sudoku_mlp w8a8", S24, "acct3", "dev_w8a8_Samsung_Galaxy_S24_acct3"),
    "sudoku_mlp_w8a8_S25": ("sudoku_mlp w8a8", S25, "acct2", "dev_w8a8_Samsung_Galaxy_S25_acct2"),
    "maze_w8a8rope16_S24": ("maze w8a8rope16", S24, "acct2", "dev_w8a8rope16_Samsung_Galaxy_S24_acct2"),
    "maze_w8a8rope16_S25": ("maze w8a8rope16", S25, "acct2", "dev_w8a8rope16_Samsung_Galaxy_S25_acct2"),
    "maze_w8a8_nofuse2_S25": ("maze w8a8_nofuse2", S25, "acct2", "dev_w8a8_nofuse2_Samsung_Galaxy_S25_acct2"),
    "sudoku_attn_w8a8_S25": ("sudoku_attn w8a8", S25, "acct2", "dev_w8a8_Samsung_Galaxy_S25_acct2"),
    "maze_fp32_S25": ("maze fp32", S25, "acct3", "dev_fp32_Samsung_Galaxy_S24_acct3"),  # no 2.45 S25 row: the S24 one
}


def load_jobs():
    return json.loads(JOBS.read_text()) if JOBS.exists() else {"compiles": {}, "rows": {}}


def save_jobs(record):
    JOBS.write_text(json.dumps(record, indent=1) + "\n")


def task_setup(task):
    """The spec (fp32 graph of one iteration, 8 iterations) and the inputs, as the paper's chains fed them."""
    assets = EDGE / "edge/assets" / task
    init = np.load(assets / "init.npz")
    puzzles = np.load(assets / ("puzzles_0_50.npz" if task == "maze" else "puzzles_0_100.npz"))
    seq = int(init["seq_len"]) + int(init["plen"])
    WORK.mkdir(exist_ok=True)
    start = {k: np.broadcast_to(init[k + "0"], (1, seq, 512)).copy() for k in ("zH", "zL")}
    np.savez(WORK / f"start_{task}.npz", z_H=start["zH"], z_L=start["zL"])
    graph = EDGE / "h1_exports_unused" / task / "stepc_H1.onnx"
    spec = {"graph": str(graph), "states": ["z_H", "z_L"], "inputs": ["inputs", "puzzle_embedding"],
            "check_state": "z_H", "start": f"start_{task}.npz", "halt": "q_halt", "limit": ITER}
    (WORK / f"spec_{task}.json").write_text(json.dumps(spec))
    n = len(puzzles["inputs"])
    inputs = {"inputs": puzzles["inputs"][:, None].astype(np.int32),
              "puzzle_embedding": np.repeat(init["emb"][None], n, axis=0).astype(np.float32)}
    return Spec.load(WORK / f"spec_{task}.json"), inputs, puzzles["labels"], graph


def exact(pred, labels):
    return float((pred.reshape(len(labels), -1) == labels).all(-1).mean())


def label(ratio):
    return "PASS" if ratio >= 0.95 else ("FAIL" if ratio < 0.5 else "WARN")


def compile_stage(acct, only):
    import qai_hub as hub
    record = load_jobs()
    for source, (owner, old) in SOURCES.items():
        if owner != acct or (only and source not in only) or source in record["compiles"]:
            continue
        cj = hub.get_job(old)
        options = cj.options.replace("--qairt_version 2.45", "").strip() + f" --qairt_version {QAIRT}"
        new = hub.submit_compile_job(model=cj.model, device=hub.Device(S25), options=options,
                                     name=f"firstlight_qairt251_{source.replace(' ', '_')}")
        record["compiles"][source] = {"account": acct, "compile_245": old, "options_245": cj.options,
                                      "model": cj.model.model_id, "options": options, "compile": new.job_id}
        save_jobs(record)
        print(source, "->", new.job_id, options, flush=True)


def host_stage(task):
    spec, inputs, labels, _ = task_setup(task)
    ref = host_run(spec, inputs)
    preds = ref.predictions.reshape(ITER, len(labels), -1)
    paper = np.load(CTL / task / "infer/host_fp32.npz")["preds"][:ITER].reshape(ITER, len(labels), -1)
    same = [float((preds[k] == paper[k]).mean()) for k in range(ITER)]
    np.savez(WORK / f"host_{task}.npz", states=ref.states, predictions=preds)
    print(task, "host exact per iteration", [exact(p, labels) for p in preds], "same as the paper's host", same)


def device_stage(row, iterations):
    from firstlight.aihub import device_run
    source, device, _, _ = ROWS[row]
    task = source.split()[0]
    spec, inputs, _, graph = task_setup(task)
    compile_job = load_jobs()["compiles"][source]["compile"]
    r = device_run(spec, graph, device, inputs, WORK / f"{row}.npz", "qnn", compile_job=compile_job,
                   iterations=iterations)
    print(row, "jobs", r.job_ids, "qairt", r.toolchain_version, flush=True)
    if not str(r.toolchain_version).startswith(QAIRT + "."):
        sys.exit(f"{row}: compile {compile_job} gives QAIRT {r.toolchain_version}, not {QAIRT}")


def score_stage():
    e3 = {(r["task"], r["prec"], r["device"], r["acct"]): r
          for r in json.loads((EDGE / "results/devices/e3_gate_phi_step2.json").read_text())["rows"]}
    first = {b["name"]: b for b in json.loads((HERE.parents[1] / "firstlight/data/phone_first_set.json").read_text())["builds"]}
    record = load_jobs()
    rows = []
    for row, (source, device, acct245, chain) in ROWS.items():
        task, prec = source.split()
        if not (WORK / f"{row}.npz").exists():
            continue
        labels = np.load(EDGE / "edge/assets" / task / ("puzzles_0_50.npz" if task == "maze" else "puzzles_0_100.npz"))["labels"]
        host_rec = np.load(CTL / task / "infer/host_fp32.npz")["preds"]
        host = np.load(WORK / f"host_{task}.npz")
        base = exact(host["predictions"][ITER - 1], labels)
        # Offline check of the scorer on the 2.45 chain: the paper's ratio and agreement from its own predictions.
        old = np.load(CTL / task / "infer" / f"{chain}.npz")
        dev245 = "S24" if chain.endswith(("S24_acct3", "S24_acct2")) else "S25"
        name245 = f"{task} {prec} Samsung Galaxy {dev245} {acct245}"
        r245, b245 = e3.get((task, prec, f"Samsung Galaxy {dev245}", acct245), {}), first.get(name245)
        ratio245_here = exact(old["preds"][ITER - 1], labels) / exact(host_rec[ITER - 1], labels)
        agree245_here = float((old["preds"][1].reshape(len(labels), -1) == host_rec[1].reshape(len(labels), -1)).mean())
        z = np.load(WORK / f"{row}.npz")
        pred = z["predictions"].reshape(z["predictions"].shape[0], len(labels), -1)
        done = pred.shape[0] >= ITER
        ratio = exact(pred[ITER - 1], labels) / base if done else None
        cos = cosine(z["iteration_2"], host["states"][1])  # states: (iteration 1..2, N, ...)
        agree = float((pred[1] == host["predictions"][1]).mean())
        jobs = json.loads((WORK / f"{row}.jobs.json").read_text())
        record["rows"][row] = jobs
        rows.append({
            "row": row, "task": task, "precision": prec, "device": device, "compile": jobs["compile"],
            "qairt": jobs.get("toolchain_version"), "iterations_run": int(pred.shape[0]),
            "device_exact_8": exact(pred[ITER - 1], labels) if done else None, "host_exact_8": base,
            "ratio": ratio, "label": label(ratio) if done else None,
            "cosine_2": cos, "agreement_2": agree,
            "cosine_245": r245.get("s2_fp32_H"), "label_245": r245.get("vv"),
            "ratio_245": b245["exact_ratio_s8"] if b245 else None, "ratio_245_rescored": ratio245_here,
            "agreement_245": 1 - b245["scores"]["pred_agree_s2"] if b245 else None,
            "agreement_245_rescored": agree245_here,
            "device_exact_per_iteration": [exact(p, labels) for p in pred],
        })
    save_jobs(record)
    out = {"threshold": THRESHOLD, "rows": rows}
    for lab in ("PASS", "FAIL"):
        sel = [r for r in rows if r["label"] == lab]
        pick = min if lab == "PASS" else max
        out[lab] = {"n": len(sel),
                    "cosine": pick((r["cosine_2"] for r in sel), default=None),
                    "agreement": pick((r["agreement_2"] for r in sel), default=None)}
    if out["PASS"]["n"] and out["FAIL"]["n"]:
        out["margin"] = {k: out["PASS"][k] - out["FAIL"][k] for k in ("cosine", "agreement")}
        out["separates"] = {k: out["FAIL"][k] < THRESHOLD[k] <= out["PASS"][k] for k in ("cosine", "agreement")}
    (HERE / "qairt_251_threshold.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                          if k != "device_exact_per_iteration"}))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))


stage = sys.argv[1]
if stage == "compile":
    compile_stage(sys.argv[2], sys.argv[3:])
elif stage == "host":
    host_stage(sys.argv[2])
elif stage == "device":
    device_stage(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else ITER)
elif stage == "score":
    score_stage()
else:
    sys.exit(f"unknown stage {stage}")
