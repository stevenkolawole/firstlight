"""Upload the extracted states to the public Hugging Face dataset firstlight-raw.

Writes README.md into the folder first, creates the dataset if it does not exist, and uploads
the folder.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

README = """---
license: cc-by-4.0
---

# FirstLight hidden states

FP16 hidden states after iterations 1 and 2 of phone and GPU builds from
[Intelligence per Iteration](https://arxiv.org/abs/2611.39471).
The manifest lists each file's shapes and checksum.

- `aihub_faults/` contains phone runs and host references. The first axis of
  `zH_steps` and `zL_steps` indexes the iterations.
- `trt_faults/work/` contains L40S and A100 runs. The `keep` array lists the iterations.
- `trt_gate/work/` contains L40S runs for 12 builds whose A100 states are missing.
- `chains/aihub_faults/` contains the full phone runs that `aihub_faults/` was cut from: the
  same file names, every iteration, in full precision (84 files, 26 GB). The manifest does not
  list them.

The states are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--repo", default="firstlight-raw")
    a = p.parse_args()
    (a.folder / "README.md").write_text(README)
    api = HfApi()
    repo = f"{api.whoami()['name']}/{a.repo}"
    api.create_repo(repo, repo_type="dataset", exist_ok=True)
    # With huggingface_hub 1.5.0's default worker count, hashing ran out of memory in an 8 GB job.
    api.upload_large_folder(
        repo_id=repo, repo_type="dataset", folder_path=str(a.folder), num_workers=2
    )
    print("UPLOAD_DONE", flush=True)


if __name__ == "__main__":
    main()
