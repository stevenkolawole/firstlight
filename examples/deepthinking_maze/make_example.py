"""Build this folder from the research files (sources and md5s in SOURCES.txt)."""
import hashlib, json, pathlib, sys
import numpy as np, onnx
src, assets = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
here = pathlib.Path(__file__).parent
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
lines = []
first = onnx.load(assets / "dt_proj_fold.onnx")
for n in first.graph.node:
    n.output[:] = ["thought" if o == "h0" else o for o in n.output]
first.graph.output[0].name = "thought"
onnx.save(first, here / "start.onnx")
lines.append(f"start.onnx  EdgeTRM/edge/assets/dt_mazes/dt_proj_fold.onnx md5 {md5(assets / 'dt_proj_fold.onnx')} (output h0 renamed thought)")
for out, name in (("step.onnx", "dt_maze33_step.onnx"), ("builds/w8a8_sym.onnx", "qdq_sym.onnx"),
                  ("builds/w8a8_ort.onnx", "qdq_ortq_asym.onnx")):
    onnx.save(onnx.load(src / name), here / out)  # external .data embedded in the one file
    lines.append(f"{out}  {name} md5 {md5(src / name)}")
x = np.load(src / "maze33_inputs_0_100.npy")[:10].astype(np.float32)[:, None]
np.savez_compressed(here / "inputs.npz", x=x)
lines.append(f"inputs.npz  maze33_inputs_0_100.npy rows 0-9 md5 {md5(src / 'maze33_inputs_0_100.npy')}")
y = np.load(src / "maze33_solutions_0_100.npy")[:10].reshape(10, 72, 72).astype(np.int8)
y[x[:, 0].max(1) == 0] = -1  # walls are not scored, as in DeepThinking's own rule
np.savez_compressed(here / "answers.npz", answers=y)
lines.append(f"answers.npz  maze33_solutions_0_100.npy rows 0-9 md5 {md5(src / 'maze33_solutions_0_100.npy')}")
spec = {"graph": "step.onnx", "states": ["thought"], "inputs": ["x"], "check_state": "thought",
        "start": "start.onnx", "halt": None, "limit": 300, "classes_axis": 1}
(here / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
lines.append(
    "weights in step.onnx, start.onnx and builds/  DeepThinking maze checkpoint training-rusty-Tayla"
    " from github.com/aks2203/deep-thinking (Bansal et al.), MIT licence: LICENSE-deepthinking"
)
(here / "SOURCES.txt").write_text("\n".join(lines) + "\n")
