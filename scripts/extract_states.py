"""Copy the hidden states after iterations 1 and 2 out of the research chain files, in fp16.

Reads every .npz under the given roots. A phone chain (`zH_steps`, `zL_steps`, iterations on axis 0)
and a host reference (a file named `host_fp32*.npz`, iterations on axis 0 of its state arrays)
keep iterations 1 and 2. A TensorRT chain (`keep` lists the kept iterations) keeps the entries for
iterations 1 and 2. A pair `carry_<build>_zH.npy`, `carry_<build>_zL.npy` (8 iterations on axis 0)
becomes `carry_<build>.npz` with iterations 1 and 2. Every other array is copied unchanged when it
is smaller than 64 MB. A second run with the same OUT adds to manifest.json.
Writes one .npz per source file under OUT, with the same relative path, and manifest.json with
the source path, the sha256 of each written file and the shapes. With --dry-run it prints the
keys and shapes only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

SMALL = 64 * 2**20
STATES = {"zH", "zL", "thought", "z0", "z1", "z2", "z3"}


def headers(path: Path) -> dict[str, tuple[list[int], str]]:
    """Return the shape and dtype of each array in an .npz, read from the headers only."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            with zf.open(name) as f:
                version = np.lib.format.read_magic(f)
                read = {(1, 0): np.lib.format.read_array_header_1_0}.get(
                    version, np.lib.format.read_array_header_2_0
                )
                shape, _, dtype = read(f)
            out[name.removesuffix(".npy")] = (list(shape), str(dtype))
    return out


def slice_file(path: Path) -> tuple[dict[str, np.ndarray], str]:
    """Return the arrays to keep from one chain file, and the rule that selected them."""
    z = np.load(path, mmap_mode="r", allow_pickle=False)
    keys = list(z.keys())
    out: dict[str, np.ndarray] = {}
    if "zH_steps" in keys:
        rule = "phone chain: iterations 1 and 2"
        for k in keys:
            if k == "carry_steps":
                out[k] = z[k][:2]
            elif k.endswith("_steps"):
                out[k] = z[k][:2].astype(np.float16)
            else:
                out[k] = z[k]
    elif "keep" in keys:
        keep = np.asarray(z["keep"]).tolist()
        idx = [keep.index(i) for i in (1, 2) if i in keep]
        rule = f"TensorRT chain: kept iterations {keep}, taking {[keep[i] for i in idx]}"
        for k in keys:
            out[k] = np.asarray(z[k])[idx]
            if k != "keep":
                out[k] = out[k].astype(np.float16)
    elif path.name.startswith("host_fp32"):
        # DeepThinking and MDEQ references keep iterations 1, 2 and the last; TRM and HRM keep 1-8.
        rule = "host reference: iterations 1 and 2"
        for k in keys:
            out[k] = z[k][:2].astype(np.float16) if k in STATES else z[k]
    else:
        rule = "other: small arrays only"
        size = {k: int(np.prod(s)) * np.dtype(d).itemsize for k, (s, d) in headers(path).items()}
        out = {k: z[k] for k in keys if size[k] < SMALL}
    return {k: np.asarray(v) for k, v in out.items()}, rule


def npy_pair(zh: Path) -> tuple[dict[str, np.ndarray], str]:
    """Return iterations 1 and 2 of a `carry_<build>_zH.npy` file and its `_zL` partner."""
    h = np.load(zh, mmap_mode="r")
    low = np.load(zh.with_name(zh.name.replace("_zH.npy", "_zL.npy")), mmap_mode="r")
    if h.shape[0] != 8 or low.shape != h.shape:
        raise ValueError(
            f"{zh}: expected 8 iterations on axis 0 in both files, got {h.shape}, {low.shape}"
        )
    arrays = {"z_H": h[:2].astype(np.float16), "z_L": low[:2].astype(np.float16)}
    return {**arrays, "keep": np.array([1, 2])}, "TensorRT chain (.npy pair): iterations 1 and 2"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    mpath = a.out / "manifest.json"
    manifest = (
        {}
        if a.dry_run or not mpath.exists()
        else {m["file"]: m for m in json.loads(mpath.read_text())}
    )
    for root in a.roots:
        for path in sorted([*root.rglob("*.npz"), *root.rglob("carry_*_zH.npy")]):
            if a.dry_run:
                info = (
                    headers(path)
                    if path.suffix == ".npz"
                    else list(np.load(path, mmap_mode="r").shape)
                )
                print(path, path.stat().st_size, json.dumps(info), flush=True)
                continue
            if path.suffix == ".npy":
                arrays, rule = npy_pair(path)
                dst = (
                    a.out
                    / root.name
                    / path.relative_to(root).with_name(path.name.replace("_zH.npy", ".npz"))
                )
            else:
                arrays, rule = slice_file(path)
                dst = a.out / root.name / path.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dst, **arrays)
            digest = hashlib.sha256(dst.read_bytes()).hexdigest()
            manifest[str(dst.relative_to(a.out))] = {
                "source": str(path.relative_to(root.parent)),
                "file": str(dst.relative_to(a.out)),
                "sha256": digest,
                "bytes": dst.stat().st_size,
                "rule": rule,
                "shapes": {k: list(v.shape) for k, v in arrays.items()},
            }
            print(dst, dst.stat().st_size, rule, flush=True)
    if not a.dry_run:
        mpath.write_text(json.dumps(list(manifest.values()), indent=1))


if __name__ == "__main__":
    main()
