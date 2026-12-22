"""Calibrated CUSUM conflict gate and EMA baseline gate.

The Dempster conflict mass ``K`` spikes at the simplex hub when a confident
belief meets a contradictory observation. A CUSUM detector accumulates::

    S_t = max(0, S_{t-1} + K_t - δ)

and fires when ``S_t > H``, distinguishing genuine silent regime flips from
stationary observation noise.

Under stationary Bernoulli noise with error rate ``p``, the expected conflict
rate for a confident opinion is bounded by ``2p(1-p)``. Calibrating the drift
``δ`` above that floor keeps the CUSUM from wandering upward on pure noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


def expected_conflict_rate(p: float) -> float:
    """Stationary expected conflict floor ``2p(1-p)`` for Bernoulli noise rate ``p``."""
    p = float(np_clip01(p))
    return 2.0 * p * (1.0 - p)


def calibrated_delta(p: float, margin: float = 0.05) -> float:
    """CUSUM drift calibrated above the stationary conflict floor.

    ``δ = 2p(1-p) + margin`` ensures negative expected drift under stationarity
    while remaining sensitive to sustained post-flip conflict.
    """
    return expected_conflict_rate(p) + float(margin)


def np_clip01(p: float) -> float:
    return max(0.0, min(1.0, float(p)))


@dataclass
class CUSUMGate:
    """One-sided CUSUM on Dempster conflict ``K``.

    Parameters
    ----------
    delta :
        Drift / allowance per step. Prefer ``calibrated_delta(p)``.
    H :
        Detection threshold. Larger ``H`` → fewer false alarms, slower detection.
    confidence_min :
        Only accumulate when prior belief exceeds this (avoids ambiguous 50/50 arms).
    online_baseline :
        If True, also track an EMA of observed ``K`` under confidence and optionally
        use ``max(delta, ema_k + margin)`` as the effective drift.
    """

    delta: float = 0.28
    H: float = 1.5
    confidence_min: float = 0.55
    online_baseline: bool = False
    online_margin: float = 0.05
    online_ema_alpha: float = 0.05

    S: float = 0.0
    triggers: int = 0
    last_K: float = 0.0
    ema_K: float = 0.0
    _armed: bool = field(default=True, repr=False)

    def effective_delta(self) -> float:
        if self.online_baseline and self.ema_K > 0.0:
            return max(self.delta, self.ema_K + self.online_margin)
        return self.delta

    def observe(self, K: float, belief: float) -> bool:
        """Ingest one conflict observation. Returns True if the gate fires."""
        self.last_K = float(K)
        fired = False
        if belief > self.confidence_min:
            if self.online_baseline:
                self.ema_K = (
                    (1.0 - self.online_ema_alpha) * self.ema_K
                    + self.online_ema_alpha * self.last_K
                )
            self.S = max(0.0, self.S + self.last_K - self.effective_delta())
            if self.S > self.H:
                fired = True
                self.triggers += 1
                self.reset()
        return fired

    def reset(self) -> None:
        self.S = 0.0

    @property
    def non_negative(self) -> bool:
        return self.S >= 0.0


@dataclass
class EMAConflictGate:
    """Baseline EMA conflict gate (v1/v2 style) for comparison with CUSUM."""

    thresh: float = 0.55
    alpha: float = 0.5
    confidence_min: float = 0.55
    ema: float = 0.0
    triggers: int = 0

    def observe(self, K: float, belief: float) -> bool:
        self.ema = (1.0 - self.alpha) * self.ema + self.alpha * float(K)
        if self.ema > self.thresh and belief > self.confidence_min:
            self.triggers += 1
            self.ema = 0.0
            return True
        return False

    def reset(self) -> None:
        self.ema = 0.0


def choose_operating_point(
    false_alarm_grid: dict,
    target_fa: float = 0.05,
) -> Optional[tuple]:
    """Pick ``(p, H, delta)`` keys with false-alarm rate at or below ``target_fa``.

    ``false_alarm_grid`` maps ``(p, H)`` → mean false alarms. Returns the
    ``(p, H)`` with lowest detection-delay companion if provided as values of
    ``(fa, delay)``, else the smallest ``H`` meeting the FA target at each ``p``.
    """
    candidates = []
    for key, val in false_alarm_grid.items():
        if isinstance(val, tuple):
            fa, delay = val
        else:
            fa, delay = float(val), None
        if fa <= target_fa:
            candidates.append((key, fa, delay))
    if not candidates:
        return None
    # Prefer lowest delay when available, else lowest H
    candidates.sort(key=lambda x: (x[2] if x[2] is not None else 0.0, x[0][1]))
    return candidates[0][0]
