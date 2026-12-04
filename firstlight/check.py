"""The check: compare a build's hidden state with the reference's, against a threshold."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABELS = {"correct", "degraded", "broken"}


@dataclass(frozen=True)
class Verdict:
    """The result of the check on one build.

    Parameters
    ----------
    passed : bool
        True when the cosine is at or above the threshold.
    cosine : float
        The cosine of the build's hidden state with the reference's.
    threshold : float
        The threshold of the build's toolchain.
    """

    passed: bool
    cosine: float
    threshold: float

    @property
    def margin(self) -> float:
        """Return the cosine minus the threshold. A negative margin means that the build failed."""
        return self.cosine - self.threshold


def cosine(device: np.ndarray, reference: np.ndarray) -> float:
    """Return the cosine of two hidden states, as a mean over the inputs.

    Parameters
    ----------
    device : np.ndarray
        The hidden state of the build, with the inputs on the first axis.
    reference : np.ndarray
        The hidden state of the reference, with the same shape.

    Returns
    -------
    float
        The cosine of each input's flattened states, averaged over the inputs.

    Raises
    ------
    ValueError
        If the shapes are different, or if a state of an input is all zeros.
    """
    if device.shape != reference.shape:
        raise ValueError(f"The shape {device.shape} is not the reference shape {reference.shape}.")
    a = device.reshape(len(device), -1).astype(np.float64)
    b = reference.reshape(len(reference), -1).astype(np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    zero = np.flatnonzero(norms == 0)
    if zero.size:
        raise ValueError(
            f"The hidden state of input {int(zero[0])} is all zeros; its cosine is not defined."
        )
    return float(((a * b).sum(axis=1) / norms).mean())


def check(score: float, threshold: float) -> Verdict:
    """Return the verdict for a build from its cosine and its toolchain's threshold.

    Parameters
    ----------
    score : float
        The cosine of the build's hidden state with the reference's.
    threshold : float
        The threshold of the build's toolchain.

    Returns
    -------
    Verdict
        A pass when the cosine is at or above the threshold.
    """
    return Verdict(passed=score >= threshold, cosine=score, threshold=threshold)


def calibrate(builds: Iterable[tuple[float, str]]) -> float:
    """Return the threshold of a toolchain: the lowest cosine of a correct build.

    Parameters
    ----------
    builds : Iterable[tuple[float, str]]
        One (cosine, label) pair for each build whose accuracy is known. The label is
        ``correct``, ``degraded`` or ``broken``.

    Returns
    -------
    float
        The lowest cosine of a build with the label ``correct``.

    Raises
    ------
    ValueError
        If a label is not one of the three, or if no build has the label ``correct``.
    """
    builds = list(builds)
    labels = {label for _, label in builds}
    if unknown := labels - LABELS:
        raise ValueError(f"The labels {sorted(unknown)} are not one of {sorted(LABELS)}.")
    scores = [s for s, label in builds if label == "correct"]
    if not scores:
        raise ValueError(f"No build has the label correct (labels found: {sorted(labels)}).")
    return min(scores)


@dataclass(frozen=True)
class DefaultThreshold:
    """The paper's thresholds for one toolchain version.

    Parameters
    ----------
    toolchain : str
        The toolchain, as ``firstlight device --toolchain`` names it: ``qnn`` or ``tensorrt``.
    version : str
        The release of the toolchain. A recorded version matches when it is the release, or the
        release and a build stamp after a dot (QAIRT gives ``2.45.0.260326154327``).
    cosine : float
        The lowest cosine of a correct build after iteration 2.
    agreement : float | None
        The lowest output agreement of a correct build after iteration 2, or None.
    source : str
        The builds that set the thresholds.
    """

    toolchain: str
    version: str
    cosine: float
    agreement: float | None
    source: str


# The values are the lowest scores of the correct builds in firstlight/data, unrounded, so that
# each default equals the paper's threshold (plan/targets.yaml: phone_threshold, gpu_threshold).
DEFAULTS: dict[tuple[str, str], DefaultThreshold] = {
    ("qnn", "2.45.0"): DefaultThreshold(
        toolchain="qnn",
        version="2.45.0",
        cosine=0.8206705575659003,
        agreement=0.7997530864197531,
        source="65 correct phone builds of the paper (phone_first_set.json)",
    ),
    ("qnn", "2.51.0"): DefaultThreshold(
        toolchain="qnn",
        version="2.51.0",
        cosine=0.8206705575659003,
        agreement=0.7997530864197531,
        source="the QAIRT 2.45.0 values, which separate 4 correct from 5 broken S24 and S25 builds "
        "compiled with QAIRT 2.51 (plan/experiments/qairt_251_threshold.md)",
    ),
    ("tensorrt", "10.13.3.9"): DefaultThreshold(
        toolchain="tensorrt",
        version="10.13.3.9",
        cosine=0.8557187052779881,
        agreement=0.385,
        source="29 correct L40S builds of the paper (gpu_builds.json)",
    ),
}


def same_version(recorded: str, release: str) -> bool:
    """Return True when a recorded version is the release, or the release and a build stamp.

    The build stamp follows a dot (QAIRT gives ``2.45.0.260326154327``).
    """
    return recorded == release or recorded.startswith(release + ".")


def release_of(version: str) -> str:
    """Return a version without its build stamp, a last component of 10 or more digits."""
    return re.sub(r"\.\d{10,}$", "", version)


def same_release(a: str, b: str) -> bool:
    """Return True when two recorded versions are of one release, whatever their build stamps."""
    return release_of(a) == release_of(b) or same_version(a, b) or same_version(b, a)


def paper_model(graph: str | Path) -> str | None:
    """Return the name of the paper's model that a graph is, or None for any other graph.

    The graph is recognised by the sha256 of its file, listed in ``data/paper_graphs.json``.
    """
    listed = json.loads((Path(__file__).parent / "data" / "paper_graphs.json").read_text())
    digest = hashlib.sha256(Path(graph).read_bytes()).hexdigest()
    return listed["graphs"].get(digest)


def default_threshold(toolchain: str, version: str) -> DefaultThreshold | None:
    """Return the paper's thresholds for a toolchain version, or None when there are none.

    Parameters
    ----------
    toolchain : str
        The toolchain that made the states.
    version : str
        The version of the toolchain, as recorded.

    Returns
    -------
    DefaultThreshold | None
        The entry of the toolchain whose release matches the version; the longest release when
        several match.
    """
    matches = [
        (release, entry)
        for (name, release), entry in DEFAULTS.items()
        if name == toolchain and same_version(version, release)
    ]
    return max(matches, key=lambda m: len(m[0]))[1] if matches else None
