"""Afa evidential metacognition: Subjective Logic + F2^n XOR exploration."""

from afa_metacog.evidential import (
    Opinion,
    dempster_conflict,
    opinions_from_counts,
    project_1d,
    simplex_to_cartesian,
)
from afa_metacog.cusum import CUSUMGate, EMAConflictGate, calibrated_delta, expected_conflict_rate

__all__ = [
    "Opinion",
    "dempster_conflict",
    "opinions_from_counts",
    "project_1d",
    "simplex_to_cartesian",
    "CUSUMGate",
    "EMAConflictGate",
    "calibrated_delta",
    "expected_conflict_rate",
]

__version__ = "0.1.0"
