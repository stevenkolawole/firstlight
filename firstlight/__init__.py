"""Check whether a compiled looped model computes the right answer on a device."""

from __future__ import annotations

from .check import DEFAULTS, DefaultThreshold, Verdict, calibrate, check, cosine, default_threshold
from .contract import export
from .host import Reference, host_run
from .model import Spec

__all__ = [
    "DEFAULTS",
    "DefaultThreshold",
    "Reference",
    "Spec",
    "Verdict",
    "calibrate",
    "check",
    "cosine",
    "default_threshold",
    "export",
    "host_run",
]
