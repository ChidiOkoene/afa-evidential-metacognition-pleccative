"""Subjective Logic / evidential (b, d, u) simplex utilities.

Opinions live on the 120-degree simplex with the invariant::

    b + d + u = 1,   b, d, u >= 0

where ``b`` is belief, ``d`` disbelief, and ``u`` uncertainty / neutrality —
a first-class third epistemic axis. The digital-twin readout projects opinions
onto a 1D axis via ``b + a·u`` (default base rate ``a = 0.5``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

ArrayLike = np.ndarray


@dataclass(frozen=True)
class Opinion:
    """A single Subjective Logic opinion on the (b, d, u) simplex."""

    b: float
    d: float
    u: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "b", float(self.b))
        object.__setattr__(self, "d", float(self.d))
        object.__setattr__(self, "u", float(self.u))

    @property
    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.b, self.d, self.u)

    def is_valid(self, atol: float = 1e-9) -> bool:
        return (
            self.b >= -atol
            and self.d >= -atol
            and self.u >= -atol
            and abs(self.b + self.d + self.u - 1.0) <= atol
        )

    def project_1d(self, base_rate: float = 0.5) -> float:
        return project_1d(self.b, self.d, self.u, base_rate=base_rate)


def opinions_from_counts(
    pos: ArrayLike,
    neg: ArrayLike,
    W: float = 2.0,
) -> Tuple[ArrayLike, ArrayLike, ArrayLike]:
    """Map positive/negative evidence counts to (b, d, u) opinions.

    Uses the standard Subjective Logic Dirichlet mapping with prior weight ``W``.
    """
    pos_arr = np.asarray(pos, dtype=float)
    neg_arr = np.asarray(neg, dtype=float)
    denom = pos_arr + neg_arr + float(W)
    b = pos_arr / denom
    d = neg_arr / denom
    u = float(W) / denom
    return b, d, u


def opinion_from_counts(pos: float, neg: float, W: float = 2.0) -> Opinion:
    b, d, u = opinions_from_counts(np.array([pos]), np.array([neg]), W=W)
    return Opinion(float(b[0]), float(d[0]), float(u[0]))


def project_1d(
    b: ArrayLike,
    d: ArrayLike | None = None,
    u: ArrayLike | None = None,
    base_rate: float = 0.5,
) -> ArrayLike:
    """Project opinions onto the 1D digital-twin axis ``ℝ`` (actually [0, 1]).

    ``E = b + a·u`` with base rate ``a`` (default 0.5). When ``b`` is an
    ``Opinion``, returns its scalar projection.
    """
    if isinstance(b, Opinion):
        return b.project_1d(base_rate=base_rate)
    b_arr = np.asarray(b, dtype=float)
    if u is None:
        raise TypeError("project_1d requires u (or an Opinion)")
    u_arr = np.asarray(u, dtype=float)
    return b_arr + float(base_rate) * u_arr


def dempster_conflict(b_old: float, d_old: float, r: float) -> float:
    """Dempster-Shafer conflict mass ``K`` between prior opinion and observation.

    Observation is encoded as a dogmatic opinion: ``(+1) → (b=1,d=0)``,
    ``(-1) → (b=0,d=1)``. Then::

        K = b_old · d_new + d_old · b_new

    ``K`` lives in ``[0, 1]`` and peaks at the simplex hub when a confident
    belief meets a contradictory observation.
    """
    b_new = 1.0 if r > 0 else 0.0
    d_new = 1.0 if r < 0 else 0.0
    return float(b_old * d_new + d_old * b_new)


def dempster_conflict_batch(
    b_old: ArrayLike,
    d_old: ArrayLike,
    r: float,
) -> ArrayLike:
    """Vectorized Dempster conflict for many arms."""
    b_new = 1.0 if r > 0 else 0.0
    d_new = 1.0 if r < 0 else 0.0
    return np.asarray(b_old, dtype=float) * d_new + np.asarray(d_old, dtype=float) * b_new


def simplex_to_cartesian(
    b: ArrayLike,
    d: ArrayLike,
    u: ArrayLike,
) -> Tuple[ArrayLike, ArrayLike]:
    """Map (b, d, u) to 2D Cartesian coordinates of the 120-degree simplex plot.

    Vertices: disbelief ``(0,0)``, belief ``(1,0)``, uncertainty ``(0.5, √3/2)``.
    """
    b_arr = np.asarray(b, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    h = np.sqrt(3.0) / 2.0
    xs = b_arr + 0.5 * u_arr
    ys = u_arr * h
    return xs, ys


def assert_simplex(b: ArrayLike, d: ArrayLike, u: ArrayLike, atol: float = 1e-9) -> None:
    """Raise ``AssertionError`` if opinions leave the simplex."""
    b_arr = np.asarray(b, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    if np.any(b_arr < -atol) or np.any(d_arr < -atol) or np.any(u_arr < -atol):
        raise AssertionError("opinion components must be non-negative")
    if np.any(np.abs(b_arr + d_arr + u_arr - 1.0) > atol):
        raise AssertionError("b + d + u must equal 1")
