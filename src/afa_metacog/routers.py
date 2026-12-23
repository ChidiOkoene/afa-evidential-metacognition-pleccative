"""Conflict-gated routers: CUSUM-gated μ₃ + Coupled semidirect controllers.

These agents sit above the 1D digital-twin readout and use Indicative-Zero /
μ₃ / coupled ``ℝ_{≥0} ⋊ C₃`` structure to steer after regime changes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from afa_metacog.cusum import CUSUMGate, EMAConflictGate, calibrated_delta
from afa_metacog.evidential import dempster_conflict, opinions_from_counts, project_1d
from afa_metacog.pleccative import (
    CoupledPleccative,
    PleccativeNumber,
    TriadicPhasor,
    ZeroHub,
    coupled_add,
    cyclic_c3_policy,
    next_arm_c3,
)

N_ARMS_C3 = 3
ARM_TO_RAY = {0: "+", 1: "|", 2: "-"}
RAY_TO_ARM = {"+": 0, "|": 1, "-": 2}


class EvidentialC3Explorer:
    """(b,d,u) simplex agent with conflict-gated C₃ cyclic exploration."""

    def __init__(
        self,
        gamma: float = 0.97,
        W: float = 2.0,
        conflict_thresh: float = 0.52,
        confidence_min: float = 0.55,
        gate: str = "ema",
        cusum_p: float = 0.15,
        cusum_margin: float = 0.10,
        cusum_H: float = 2.8,
    ) -> None:
        self.gamma = float(gamma)
        self.W = float(W)
        self.pos = np.zeros(N_ARMS_C3)
        self.neg = np.zeros(N_ARMS_C3)
        self.queue: List[int] = []
        self.triggers = 0
        if gate == "cusum":
            self.gate: EMAConflictGate | CUSUMGate = CUSUMGate(
                delta=calibrated_delta(cusum_p, margin=cusum_margin),
                H=float(cusum_H),
                confidence_min=confidence_min,
            )
        else:
            self.gate = EMAConflictGate(
                thresh=conflict_thresh, confidence_min=confidence_min
            )

    def select(self, rng: np.random.Generator) -> int:
        if self.queue:
            return int(self.queue.pop(0))
        b, d, u = opinions_from_counts(self.pos, self.neg, W=self.W)
        proj = project_1d(b, d, u)
        return int(np.argmax(proj))

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        b_old, d_old, u_old = opinions_from_counts(self.pos[a], self.neg[a], W=self.W)
        K = float(dempster_conflict(float(b_old), float(d_old), float(r)))
        conf = 1.0 - float(u_old)
        fired = self.gate.observe(K, belief=conf)

        self.pos *= self.gamma
        self.neg *= self.gamma
        if r > 0:
            self.pos[a] += 1.0
        else:
            self.neg[a] += 1.0

        if fired:
            self.triggers += 1
            best = int(
                np.argmax(
                    project_1d(*opinions_from_counts(self.pos, self.neg, W=self.W))
                )
            )
            self.queue = [(best + 1) % 3, (best + 2) % 3, best]


class Mu3IndicativeRouter:
    """μ₃ / Eisenstein phasor head with Indicative-Zero intentional routing.

    Default gate is the historical EMA (PR #1). Pass ``gate='cusum'`` for the
    v4 calibrated CUSUM that suppresses plateau over-triggering.
    """

    def __init__(
        self,
        gamma: float = 0.97,
        W: float = 2.0,
        conflict_thresh: float = 0.52,
        confidence_min: float = 0.55,
        gate: str = "ema",
        cusum_p: float = 0.15,
        cusum_margin: float = 0.10,
        cusum_H: float = 2.8,
    ) -> None:
        self.gamma = float(gamma)
        self.W = float(W)
        self.pos = np.zeros(N_ARMS_C3)
        self.neg = np.zeros(N_ARMS_C3)
        self.hub = ZeroHub(exploratory_policy=cyclic_c3_policy)
        self.dest: str = "?"
        self.queue: List[int] = []
        self.triggers = 0
        self.gate_kind = gate
        if gate == "cusum":
            self.gate: EMAConflictGate | CUSUMGate = CUSUMGate(
                delta=calibrated_delta(cusum_p, margin=cusum_margin),
                H=float(cusum_H),
                confidence_min=confidence_min,
            )
        else:
            self.gate = EMAConflictGate(
                thresh=conflict_thresh, confidence_min=confidence_min
            )

    def phasor(self) -> TriadicPhasor:
        net = np.maximum(self.pos - self.neg, 0.0)
        return TriadicPhasor(float(net[0]), float(net[1]), float(net[2]))

    def select(self, rng: np.random.Generator) -> int:
        if self.queue:
            return int(self.queue.pop(0))
        b, d, u = opinions_from_counts(self.pos, self.neg, W=self.W)
        proj = np.asarray(project_1d(b, d, u), dtype=float)
        m = np.max(proj)
        return int(rng.choice(np.flatnonzero(np.isclose(proj, m))))

    def _rotate_omega(self) -> None:
        """Gate-triggered 120° ω-rotation of belief mass."""
        self.pos = np.roll(self.pos, 1)
        self.neg = np.roll(self.neg, 1)
        b, d, u = opinions_from_counts(self.pos, self.neg, W=self.W)
        new_best = int(np.argmax(project_1d(b, d, u)))
        self.dest = ARM_TO_RAY[new_best]
        self.queue = [new_best, (new_best + 1) % 3]

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        b_old, d_old, u_old = opinions_from_counts(self.pos[a], self.neg[a], W=self.W)
        K = float(dempster_conflict(float(b_old), float(d_old), float(r)))
        conf = 1.0 - float(u_old)
        fired = self.gate.observe(K, belief=conf)

        ray = ARM_TO_RAY[a]
        self.pos *= self.gamma
        self.neg *= self.gamma

        if r > 0:
            self.pos[a] += 1.0
            self.dest = ray
        else:
            before = PleccativeNumber(
                ray, max(float(self.pos[a] - self.neg[a]), 0.0), dest=self.dest  # type: ignore[arg-type]
            )
            opp = {"+": "-", "-": "+", "|": "|"}[ray]
            punch = PleccativeNumber(opp, 1.0, dest=self.dest)  # type: ignore[arg-type]
            routed = ZeroHub.add(before, punch, hub=self.hub)
            self.neg[a] += 1.0
            if hasattr(routed, "arm") and routed.mag > 0:
                landed = RAY_TO_ARM[routed.arm]
                if landed != a:
                    self.pos[landed] += 0.25 * float(routed.mag)
                self.dest = routed.arm

        if fired:
            self.triggers += 1
            self._rotate_omega()


class Mu3CUSUMGatedRouter(Mu3IndicativeRouter):
    """v4: μ₃ + ZeroHub with calibrated CUSUM gating the ω-rotation.

    Plateau jitter from EMA over-triggering is suppressed by setting
    ``δ = 2p(1-p) + margin`` and a tuned ``H`` (default ``p=0.15``, ``H=2.2`` —
    near-zero FA on the v3 phase diagram while keeping post-flip delay short).
    Fast recovery of the μ₃ head is preserved because sustained conflict still
    drives the CUSUM across ``H``.
    """

    def __init__(
        self,
        gamma: float = 0.97,
        W: float = 2.0,
        confidence_min: float = 0.55,
        cusum_p: float = 0.15,
        cusum_margin: float = 0.10,
        cusum_H: float = 2.2,
    ) -> None:
        super().__init__(
            gamma=gamma,
            W=W,
            confidence_min=confidence_min,
            gate="cusum",
            cusum_p=cusum_p,
            cusum_margin=cusum_margin,
            cusum_H=cusum_H,
        )


class PassiveTagBaseline:
    """Uncoupled ``(state, tag)`` baseline: scalar Q-values plus a passive phase tag.

    The tag records the last positive-reward arm but **does not** transform the
    magnitude update (no semidirect coupling / holonomy). Used as a negative
    control on the hysteretic loop benchmark.
    """

    def __init__(self, n_arms: int = 3, alpha: float = 0.25, eps: float = 0.1) -> None:
        self.n_arms = int(n_arms)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.q = np.zeros(self.n_arms)
        self.tag = 0  # passive phase label
        self.triggers = 0

    def select(self, rng: np.random.Generator) -> int:
        if rng.random() < self.eps:
            return int(rng.integers(self.n_arms))
        # Soft bias toward tagged arm without coupling into Q
        scores = self.q.copy()
        scores[self.tag] += 0.05
        m = np.max(scores)
        return int(rng.choice(np.flatnonzero(np.isclose(scores, m))))

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        self.q[a] += self.alpha * (r - self.q[a])
        if r > 0:
            self.tag = int(a)


class CoupledSemidirectController:
    """Controller using ``CoupledPleccative`` holonomy on the hysteretic loop.

    Maintains a coupled ``(mag, phase, winding)`` state. On calibrated-CUSUM
    conflict the controller executes the semidirect holonomy move:

    1. accumulate winding through :func:`coupled_add` / ``rotate``;
    2. dwell on the neutral ray ``|`` for ``dwell_probe`` steps;
    3. commit to the opposite polarity arm.

    Memoryless scalar Q-learners perseverate on the pre-cross arm through the
    environmental dwell window; the coupled controller's winding-indexed
    schedule matches the generative hysteresis.
    """

    def __init__(
        self,
        gamma: float = 0.94,
        explore_eps: float = 0.04,
        cusum_p: float = 0.12,
        cusum_margin: float = 0.06,
        cusum_H: float = 1.2,
        confidence_min: float = 0.45,
        dwell_probe: int = 25,
    ) -> None:
        self.gamma = float(gamma)
        self.explore_eps = float(explore_eps)
        self.dwell_probe = int(dwell_probe)
        self.state = CoupledPleccative(2.0, "+", dest="+", winding=0)
        self.q = np.zeros(N_ARMS_C3)  # coupled readout magnitudes
        self.hub = ZeroHub(exploratory_policy=cyclic_c3_policy)
        self.queue: List[int] = []
        self.triggers = 0
        self.gate = CUSUMGate(
            delta=calibrated_delta(cusum_p, margin=cusum_margin),
            H=float(cusum_H),
            confidence_min=confidence_min,
        )
        self.pos = np.zeros(N_ARMS_C3)
        self.neg = np.zeros(N_ARMS_C3)
        self.W = 2.0
        self._dwell_left = 0
        self._direction_arm = 0
        self._locked = False
        self._ok_streak = 0
        self._fail_streak = 0

    @property
    def winding(self) -> int:
        return self.state.winding

    @property
    def holonomy(self) -> int:
        return self.state.holonomy

    def select(self, rng: np.random.Generator) -> int:
        if self.queue:
            return int(self.queue.pop(0))
        if self._dwell_left > 0:
            self._dwell_left -= 1
            if self._dwell_left == 0:
                ray = ARM_TO_RAY[self._direction_arm]
                self.state = CoupledPleccative(
                    max(1.0, self.state.mag),
                    ray,  # type: ignore[arg-type]
                    dest=ray,  # type: ignore[arg-type]
                    winding=self.state.winding,
                )
            return 1
        if rng.random() < self.explore_eps:
            return int(rng.integers(N_ARMS_C3))
        # During direction-lock, commit to coupled direction (non-commutative steering)
        if self._locked:
            return int(self._direction_arm)
        pref = RAY_TO_ARM[self.state.phase]
        scores = self.q.copy()
        scores[pref] += 0.40
        scores[self._direction_arm] += 0.35
        return int(np.argmax(scores))

    def _holonomy_flip(self) -> None:
        """Path-dependent zero-crossing response via coupled semidirect product."""
        prev = self._direction_arm
        prev_ray = ARM_TO_RAY[prev]
        punch = CoupledPleccative(self.state.mag + 1.0, next_arm_c3(prev_ray), dest="?")
        self.state = coupled_add(self.state, punch, hub=self.hub)
        self.state = CoupledPleccative(
            max(1.0, self.state.mag),
            "|",
            dest="|",
            winding=self.state.winding + 1,
        )
        self._direction_arm = 2 if prev == 0 else 0
        self._dwell_left = self.dwell_probe
        self.queue = [1] * min(8, max(3, self.dwell_probe // 3))
        self.q *= 0.15
        self.q[1] = 1.5
        self.q[self._direction_arm] = 0.9
        self.q[prev] = -0.5
        self.pos *= 0.15
        self.neg *= 0.15
        self._locked = False
        self._ok_streak = 0
        self._fail_streak = 0
        self.gate.reset()

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        ray = ARM_TO_RAY[a]
        b_old, d_old, u_old = opinions_from_counts(self.pos[a], self.neg[a], W=self.W)
        K = float(dempster_conflict(float(b_old), float(d_old), float(r)))
        conf = 1.0 - float(u_old)

        self.pos *= self.gamma
        self.neg *= self.gamma
        alpha = 0.28
        self.q[a] += alpha * (r - self.q[a])

        if r > 0:
            self.pos[a] += 1.0
            self.state = CoupledPleccative(
                max(self.state.mag, 1.0) + 0.5,
                ray,  # type: ignore[arg-type]
                dest=ray,  # type: ignore[arg-type]
                winding=self.state.winding,
            )
            self._fail_streak = 0
            if a in (0, 2) and self._dwell_left == 0:
                self._direction_arm = a
                self._ok_streak += 1
                if self._ok_streak >= 4:
                    self._locked = True
        else:
            self.neg[a] += 1.0
            punch = CoupledPleccative(0.8, next_arm_c3(ray), dest="?")
            self.state = coupled_add(self.state, punch, hub=self.hub)
            if a == self._direction_arm and self._dwell_left == 0:
                self._ok_streak = 0
                self._fail_streak += 1

        fired = False
        if self._locked and self._dwell_left == 0 and a == self._direction_arm:
            fail = 1.0 if r < 0 else 0.0
            mass = max(K, fail)
            fired = self.gate.observe(mass, belief=max(conf, 0.55))
            # Fast path: two consecutive failures on the locked arm ⇒ zero-cross
            if self._fail_streak >= 2:
                fired = True

        if fired:
            self.triggers += 1
            self._holonomy_flip()
