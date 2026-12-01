"""Download the fp32 graph of this example from Hugging Face into this folder as step.onnx."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

REPO, FILE = "stevenkolawole/firstlight-examples", "hrm_maze/step.onnx"
MD5 = "dfe3c026985242fa34919ad2504749df"
GRAPH = Path(__file__).parent / "step.onnx"


def fetch() -> Path:
    """Return the graph, downloaded and copied here if it is not here.

    Raises
    ------
    RuntimeError
        If the downloaded file does not have the md5 of the graph.
    """
    if GRAPH.exists():
        return GRAPH
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(REPO, FILE))
    got = hashlib.md5(path.read_bytes()).hexdigest()
    if got != MD5:
        raise RuntimeError(f"{path} has the md5 {got}, not {MD5}.")
    shutil.copyfile(path, GRAPH)
    return GRAPH


if __name__ == "__main__":
    print(fetch())
