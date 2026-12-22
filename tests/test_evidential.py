"""Simplex invariants and Dempster conflict bounds."""

from __future__ import annotations

import numpy as np
import pytest

from afa_metacog.evidential import (
    Opinion,
    assert_simplex,
    dempster_conflict,
    opinions_from_counts,
    project_1d,
    simplex_to_cartesian,
)


def test_opinion_simplex_invariant():
    op = Opinion(0.2, 0.3, 0.5)
    assert op.is_valid()
    assert abs(op.b + op.d + op.u - 1.0) < 1e-12


def test_opinions_from_counts_nonnegative_and_sum_to_one():
    pos = np.array([0.0, 3.0, 1.5])
    neg = np.array([0.0, 1.0, 4.0])
    b, d, u = opinions_from_counts(pos, neg, W=2.0)
    assert np.all(b >= 0) and np.all(d >= 0) and np.all(u >= 0)
    assert np.allclose(b + d + u, 1.0)
    assert_simplex(b, d, u)


def test_dempster_conflict_bounds():
    # Confident belief contradicted by negative observation → high K
    K = dempster_conflict(0.9, 0.05, -1.0)
    assert 0.0 <= K <= 1.0
    assert K == pytest.approx(0.9)
    # Agreement → zero conflict
    assert dempster_conflict(0.9, 0.05, 1.0) == pytest.approx(0.05)
    assert dempster_conflict(0.1, 0.8, -1.0) == pytest.approx(0.1)


def test_project_1d_base_rate():
    b, d, u = 0.4, 0.2, 0.4
    assert project_1d(b, d, u, base_rate=0.5) == pytest.approx(0.6)
    op = Opinion(0.4, 0.2, 0.4)
    assert op.project_1d() == pytest.approx(0.6)


def test_simplex_to_cartesian_vertices():
    # Belief vertex (b=1)
    xs, ys = simplex_to_cartesian(1.0, 0.0, 0.0)
    assert float(xs) == pytest.approx(1.0)
    assert float(ys) == pytest.approx(0.0)
    # Uncertainty vertex (u=1)
    xs, ys = simplex_to_cartesian(0.0, 0.0, 1.0)
    assert float(xs) == pytest.approx(0.5)
    assert float(ys) == pytest.approx(np.sqrt(3) / 2)
