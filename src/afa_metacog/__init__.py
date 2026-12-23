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
    CoupledPleccative,
    NaiveYRay,
    PleccativeNumber,
    TriadicPhasor,
    ZeroHub,
)
from afa_metacog.explorer import (
    HierarchicalAfaAgent,
    WalshHadamardAfaAgent,
    make_v4_scaling_agent,
)
from afa_metacog.routers import Mu3CUSUMGatedRouter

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
    "CoupledPleccative",
    "WalshHadamardAfaAgent",
    "HierarchicalAfaAgent",
    "make_v4_scaling_agent",
    "Mu3CUSUMGatedRouter",
]

__version__ = "0.2.0"
