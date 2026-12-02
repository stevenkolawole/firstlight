"""Check whether a compiled looped model computes the right answer on a device."""

from __future__ import annotations

from .check import DEFAULTS, DefaultThreshold, Verdict, calibrate, check, cosine, default_threshold
from .contract import export
from .host import Reference, Repair, host_run, repair
from .model import Spec

__all__ = [
    "DEFAULTS",
    "DefaultThreshold",
    "Reference",
    "Repair",
    "Spec",
    "Verdict",
    "calibrate",
    "check",
    "cosine",
    "default_threshold",
    "export",
    "host_run",
    "repair",
]
