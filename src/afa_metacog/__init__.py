"""Afa evidential metacognition: Subjective Logic + F2^n XOR exploration."""

from afa_metacog.evidential import (
    Opinion,
    dempster_conflict,
    opinions_from_counts,
    project_1d,
    simplex_to_cartesian,
)
from afa_metacog.cusum import CUSUMGate, EMAConflictGate, calibrated_delta, expected_conflict_rate
from afa_metacog.pleccative import (
    BranchingResult,
    NaiveYRay,
    PleccativeNumber,
    TriadicPhasor,
    ZeroHub,
)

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
    "PleccativeNumber",
    "ZeroHub",
    "BranchingResult",
    "TriadicPhasor",
    "NaiveYRay",
]

__version__ = "0.1.0"
