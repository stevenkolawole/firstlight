"""Measure DT maze33 builds under ONNX Runtime CPU: cosine at iterations 1, 2 and accuracy at 300."""
import sys, time, json, numpy as np, onnx, onnxruntime as ort
D = sys.argv[1]; A = sys.argv[2]; N = int(sys.argv[3]); L = int(sys.argv[4])
first = onnx.load(A + "/dt_proj_fold.onnx")
for n in first.graph.node:
    n.output[:] = ["thought" if o == "h0" else o for o in n.output]
first.graph.output[0].name = "thought"
onnx.save(first, D + "/dt/start.onnx")
x = np.load(D + "/dt/maze33_inputs_0_100.npy")[:N].astype(np.float32)
y = np.load(D + "/dt/maze33_solutions_0_100.npy")[:N].reshape(N, -1)
mask = x.max(1).reshape(N, -1)
def sess(p, level):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    if level == "disable": so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
s0 = sess(D + "/dt/start.onnx", "default")
def run(path, level):
    s = sess(path, level); st, ok = [], []
    t = time.time()
    for i in range(N):
        h = s0.run(["thought"], {"x": x[i:i+1]})[0]; kept = []
        for it in range(L):
            h, lg = s.run(["thought_out", "logits"], {"thought": h, "x": x[i:i+1]})
            if it < 2: kept.append(h[0])
        ok.append(bool(((lg.argmax(1).reshape(-1) * mask[i]) == y[i]).all()))
        st.append(kept)
    return np.array(st).swapaxes(0, 1), float(np.mean(ok)), (time.time() - t) / (N * L)
def cos(a, b):
    a = a.reshape(len(a), -1).astype(np.float64); b = b.reshape(len(b), -1).astype(np.float64)
    return float(((a*b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).mean())
ref, acc, sec = run(D + "/dt/dt_maze33_step.onnx", "default")
out = {"N": N, "L": L, "fp32_default": {"acc": acc, "s_per_iter": sec}}
if N <= 10:
    h = np.load(D + "/dt/dt_host_first10.npz")
    out["fp32_vs_paper_host"] = [cos(ref[k], h["thought"][k][:N]) for k in (0, 1)]
    out["fp32_vs_paper_host_maxabs"] = float(np.abs(ref - h["thought"][:, :N]).max())
for g in ("dt_maze33_step", "qdq_fold", "qdq_sym", "qdq_ortq_asym"):
    for level in ("default", "disable"):
        s, acc, sec = run(D + f"/dt/{g}.onnx", level)
        out[f"{g}_{level}"] = {"cos1": cos(s[0], ref[0]), "cos2": cos(s[1], ref[1]), "acc": acc,
                               "s_per_iter": round(sec, 4)}
        print(g, level, out[f"{g}_{level}"], flush=True)
json.dump(out, open(D + f"/dt_measure_N{N}_L{L}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}))
