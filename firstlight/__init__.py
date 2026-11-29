"""Check whether a compiled looped model computes the right answer on a device."""

from __future__ import annotations

from .check import Verdict, calibrate, check, cosine
from .model import Spec

__all__ = ["Spec", "Verdict", "calibrate", "check", "cosine"]
