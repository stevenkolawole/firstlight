"""Check whether a compiled looped model computes the right answer on a device."""

from __future__ import annotations

from .check import Verdict, calibrate, check, cosine

__all__ = ["Verdict", "calibrate", "check", "cosine"]
