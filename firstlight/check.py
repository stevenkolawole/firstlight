"""The check: compare a build's hidden state with the reference's, against a threshold."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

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
