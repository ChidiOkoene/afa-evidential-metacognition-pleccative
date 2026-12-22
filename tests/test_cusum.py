"""CUSUM non-negativity / reset invariants and calibration helpers."""

from __future__ import annotations

import numpy as np
import pytest

from afa_metacog.cusum import (
    CUSUMGate,
    EMAConflictGate,
    calibrated_delta,
    expected_conflict_rate,
)


def test_expected_conflict_rate_and_delta():
    assert expected_conflict_rate(0.15) == pytest.approx(2 * 0.15 * 0.85)
    assert calibrated_delta(0.15, margin=0.05) == pytest.approx(2 * 0.15 * 0.85 + 0.05)


def test_cusum_non_negative_and_reset_on_fire():
    gate = CUSUMGate(delta=0.2, H=1.0, confidence_min=0.5)
    fired = False
    for _ in range(20):
        fired = gate.observe(K=0.9, belief=0.9) or fired
        assert gate.S >= 0.0
        assert gate.non_negative
    assert fired
    assert gate.triggers >= 1
    # After fire, accumulator resets
    assert gate.S == pytest.approx(0.0)


def test_cusum_ignores_low_confidence():
    gate = CUSUMGate(delta=0.1, H=0.5, confidence_min=0.55)
    for _ in range(50):
        gate.observe(K=1.0, belief=0.4)
    assert gate.triggers == 0
    assert gate.S == pytest.approx(0.0)


def test_calibrated_delta_keeps_stationary_drift_negative():
    """Under stationary failure rate p, E[fail - δ] < 0 when margin > 0."""
    rng = np.random.default_rng(0)
    p = 0.15
    delta = calibrated_delta(p, margin=0.05)
    # Bernoulli failures
    fails = rng.random(20000) < p
    assert float(np.mean(fails) - delta) < 0.0


def test_ema_gate_triggers_and_resets():
    gate = EMAConflictGate(thresh=0.5, alpha=0.5, confidence_min=0.55)
    # Sustained high conflict with high belief
    fired = False
    for _ in range(10):
        fired = gate.observe(K=0.9, belief=0.8) or fired
    assert fired
    assert gate.triggers >= 1
    assert gate.ema == pytest.approx(0.0)
