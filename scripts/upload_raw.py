"""Upload the extracted states to the private Hugging Face dataset firstlight-raw.

Writes README.md into the folder first, creates the dataset as private if it does not exist,
uploads the folder, and fails if the dataset is not private afterwards.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

README = """# firstlight-raw (private)

Hidden states after iterations 1 and 2 of the device builds behind "Intelligence per Iteration",
in fp16, cut from the research chain files by `scripts/extract_states.py` of the FirstLight repo.
`manifest.json` gives each file's source, sha256, shapes and the rule that cut it.

- `aihub_faults/<model>/dev_<precision>_<device>_<account>.npz`: Qualcomm AI Hub phone builds.
  `zH_steps`, `zL_steps` hold iterations 1 and 2 (axis 0). `host_fp32_n8.npz` is the host reference.
- `trt_faults/work/<gpu>/<model>/carry_<build>.npz`: TensorRT builds on the L40S and the A100.
  `keep` lists the iterations kept (counted from 1).
- `trt_gate/work/<model>/carry_<build>.npz`: the TRM and HRM builds of the older TensorRT script.
  **These are the L40S builds' states.** The script wrote both GPUs' states to the same path, and
  the A100's were overwritten: recomputed from these files, the L40S cosines match the records to
  1e-7 and the A100 cosines only to 5e-3. The A100's states for these 12 builds do not exist.

Replay (`scripts/replay_check.py`): every iteration-2 cosine of the 72 held-out phone builds and the
50 builds on each GPU recomputes from these files to within 1e-5 of the record (5e-3 for the 12
A100 builds above), and the check's verdicts do not change.
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--repo", default="firstlight-raw")
    a = p.parse_args()
    (a.folder / "README.md").write_text(README)
    api = HfApi()
    repo = f"{api.whoami()['name']}/{a.repo}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo).private:
        raise RuntimeError(f"{repo} is not private; nothing was uploaded.")
    # With huggingface_hub 1.5.0's default worker count, hashing ran out of memory in an 8 GB job.
    api.upload_large_folder(
        repo_id=repo, repo_type="dataset", folder_path=str(a.folder), num_workers=2
    )
    if not api.dataset_info(repo).private:
        raise RuntimeError(f"{repo} is not private after the upload.")
    print("UPLOAD_DONE private", flush=True)


if __name__ == "__main__":
    main()
