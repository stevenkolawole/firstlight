"""Score a detector on the builds of the benchmark, with the paper's baselines as detectors."""

from __future__ import annotations

import importlib
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path

from .check import calibrate
from .replay import Misses, _misses

DATA = Path(__file__).parent / "data"
# Each set: the builds that set the threshold, then the held-out builds that the threshold scores.
SETS = {
    "phones": ("phones_threshold", "phones_held_out"),
    "a100": ("gpus_threshold", "gpus_held_out"),
}

Detector = Callable[[dict[str, float]], float]


def census() -> list[dict]:
    """Return the records of the 280 builds of the paper's census.

    Returns
    -------
    list[dict]
        One dict for each build, with its ``set``, ``label`` and ``signals`` (docs/dataset.md).
    """
    return json.loads((DATA / "build_census.json").read_text())["rows"]


def load(name: str) -> Detector:
    """Return the detector that ``name`` gives.

    Parameters
    ----------
    name : str
        ``module:function`` for an importable module, or ``path/to/file.py:function``.

    Returns
    -------
    Detector
        A function that gives a score to the signals of one build. A higher score means
        that the build is more likely correct.

    Raises
    ------
    ValueError
        If ``name`` has no ``:`` or the function is not in the module.
    """
    source, _, function = name.rpartition(":")
    if not source or not function:
        raise ValueError(f"Give the detector as module:function or file.py:function, not {name!r}.")
    if source.endswith(".py"):
        spec = importlib.util.spec_from_file_location(Path(source).stem, source)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot read the detector file {source!r}.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(source)
    if not callable(found := getattr(module, function, None)):
        raise ValueError(f"{source!r} has no function {function!r}.")
    return found


def bench(detector: Detector) -> dict[str, tuple[float, Misses] | None]:
    """Return the threshold and the misses of a detector on each set of the benchmark.

    The threshold is the lowest score of a correct build of the threshold builds of the set.
    A broken held-out build is missed when its score is at or above the threshold; a correct
    held-out build is flagged when its score is below it.

    Parameters
    ----------
    detector : Detector
        A function of the signals of one build (a dict). A higher score means more likely
        correct. A ``KeyError`` means that a signal that it reads is not recorded for the set.

    Returns
    -------
    dict[str, tuple[float, Misses] | None]
        For each set, the threshold and the misses, or None when the detector reads a signal
        that a build of the set does not have.
    """
    rows = census()
    out: dict[str, tuple[float, Misses] | None] = {}
    for name, (train, test) in SETS.items():
        try:
            scored = {
                part: [(detector(dict(r["signals"])), r["label"]) for r in rows if r["set"] == part]
                for part in (train, test)
            }
        except KeyError:
            out[name] = None
            continue
        out[name] = (calibrate(scored[train]), _misses(scored[train], scored[test]))
    return out


def hidden_state_2(signals: dict[str, float]) -> float:
    """Return the cosine after iteration 2: the check of FirstLight."""
    return signals["cosine_2"]


def hidden_state_1(signals: dict[str, float]) -> float:
    """Return the cosine after iteration 1."""
    return signals["cosine_1"]


def output_agreement_2(signals: dict[str, float]) -> float:
    """Return the output agreement after iteration 2."""
    return signals["output_agreement_2"]


def output_agreement_1(signals: dict[str, float]) -> float:
    """Return the output agreement after iteration 1."""
    return signals["output_agreement_1"]


def projected_distance_8(signals: dict[str, float]) -> float:
    """Return minus the DiFR distance after iteration 8 (Karvonen et al., 2025): a distance is
    higher on a broken build."""
    return -signals["projected_distance_8"]
