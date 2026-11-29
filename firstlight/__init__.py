"""Check whether a compiled looped model computes the right answer on a device."""

from __future__ import annotations

from .check import Verdict, calibrate, check, cosine
from .host import Reference, host_run
from .model import Spec

__all__ = ["Reference", "Spec", "Verdict", "calibrate", "check", "cosine", "host_run"]
