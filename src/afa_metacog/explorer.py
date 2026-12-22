"""Cyclic F₂ⁿ XOR explorers (flat and bit-factorized) plus random-permutation ablation.

The Afa-inspired explorer traverses the hypercube by XOR with masks ordered by
descending Hamming weight (high-contrast complementary jumps first).

The bit-factorized agent avoids the naive ``credit all n bits on +1`` failure mode
by learning a linear digital twin on ±1 bit features via residual RLS
(match-fraction rewards are linear in bit agreement). After CUSUM-detected
regime flips it runs an O(n) recovery schedule: structured XOR probes plus a
Hamming-ball-1 local refinement around the RLS estimate.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from afa_metacog.cusum import CUSUMGate, EMAConflictGate, calibrated_delta
from afa_metacog.evidential import dempster_conflict, opinions_from_counts, project_1d


def hamming_weight(x: int) -> int:
    return int(bin(int(x)).count("1"))


def afa_masks(n: int) -> List[int]:
    """Non-zero masks on F₂ⁿ ordered by descending Hamming weight, then value."""
    masks = list(range(1, 1 << n))
    masks.sort(key=lambda m: (-hamming_weight(m), m))
    return masks


def single_bit_masks(n: int) -> List[int]:
    return [1 << i for i in range(n)]


def action_to_pm1(a: int, n: int) -> np.ndarray:
    """Map action bits to ±1 feature vector (1 → +1, 0 → -1)."""
    x = np.empty(n, dtype=float)
    for i in range(n):
        x[i] = 1.0 if ((a >> i) & 1) else -1.0
    return x


def hamming_ball1(center: int, n: int) -> List[int]:
    return [center] + [center ^ (1 << i) for i in range(n)]


ExplorerKind = Literal["afa_xor", "rand_perm", "uniform"]


class FlatEvidentialExplorer:
    """Flat O(2ⁿ) evidential agent with conflict-gated hypercube / permutation sweep."""

    def __init__(
        self,
        n: int,
        explorer: ExplorerKind = "afa_xor",
        gamma: float = 0.985,
        W: float = 2.0,
        gate: Literal["ema", "cusum"] = "ema",
        conflict_thresh: float = 0.52,
        cusum_delta: float = 0.25,
        cusum_H: float = 1.1,
        confidence_min: float = 0.55,
    ) -> None:
        self.n = int(n)
        self.n_states = 1 << self.n
        self.explorer = explorer
        self.gamma = float(gamma)
        self.W = float(W)
        self.confidence_min = float(confidence_min)
        self.pos = np.zeros(self.n_states)
        self.neg = np.zeros(self.n_states)
        self.explore_mode = False
        self.queue: List[int] = []
        self.triggers = 0
        self.trajectory: List[tuple] = []
        self.masks = afa_masks(self.n)
        if gate == "ema":
            self.gate: EMAConflictGate | CUSUMGate = EMAConflictGate(
                thresh=conflict_thresh, confidence_min=confidence_min
            )
        else:
            self.gate = CUSUMGate(
                delta=cusum_delta, H=cusum_H, confidence_min=confidence_min
            )

    def opinion(self, a: int) -> tuple:
        b, d, u = opinions_from_counts(self.pos[a], self.neg[a], W=self.W)
        return float(np.asarray(b)), float(np.asarray(d)), float(np.asarray(u))

    def all_opinions(self) -> tuple:
        return opinions_from_counts(self.pos, self.neg, W=self.W)

    def select(self, rng: np.random.Generator) -> int:
        b, d, u = self.all_opinions()
        proj = project_1d(b, d, u)

        if self.explore_mode:
            best_idx = int(np.argmax(b - d))
            if (b[best_idx] - d[best_idx]) > 0.35 and u[best_idx] < 0.55:
                self.explore_mode = False
                a = best_idx
            elif len(self.queue) > 0:
                a = int(self.queue.pop(0))
            else:
                self.explore_mode = False
                a = int(np.argmax(proj))
        else:
            score = proj + 0.25 * u
            m = np.max(score)
            a = int(rng.choice(np.flatnonzero(np.isclose(score, m))))

        self.trajectory.append(self.opinion(a))
        return a

    def _build_queue(self, anchor: int, rng: np.random.Generator) -> List[int]:
        if self.explorer == "afa_xor":
            return [anchor ^ mask for mask in self.masks]
        if self.explorer == "rand_perm":
            rest = [x for x in range(self.n_states) if x != anchor]
            rng.shuffle(rest)
            return rest
        return [int(rng.integers(self.n_states)) for _ in range(self.n_states - 1)]

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        b_old, d_old, _ = self.opinion(a)
        K = dempster_conflict(b_old, d_old, r)
        fired = self.gate.observe(K, b_old)

        self.pos *= self.gamma
        self.neg *= self.gamma
        if r > 0:
            self.pos[a] += 1.0
        else:
            self.neg[a] += 1.0

        if fired:
            self.triggers += 1
            self.pos *= 0.20
            self.neg *= 0.20
            self.explore_mode = True
            if rng is None:
                rng = np.random.default_rng()
            self.queue = self._build_queue(a, rng)


class BitFactorizedAfaAgent:
    """O(n) compositional Afa agent with residual RLS credit assignment.

    Credit assignment
    -----------------
    Match-fraction rewards satisfy ``E[R | a] = ((1-2p)/n) · x(a) · θ`` where
    ``x(a), θ ∈ {±1}^n``. Updating weights by the residual ``r - Ê[r]`` means a
    ``+1`` that is already explained by ``n-1`` correct bits does **not**
    reinforce the remaining wrong bit (the classic bulk-credit bug).

    Exploration / recovery
    ----------------------
    - Cold start & post-flip: Thompson-style RLS probing (budget ``Θ(n)``).
    - For ``n ≤ 4`` (classic 16-state Afa base), also run a full descending-
      Hamming-weight XOR sweep (completes the hypercube).
    - Local refine: evaluate the Hamming ball of radius 1 around the RLS
      estimate (``n+1`` candidates) and lock onto the empirical best.
    - Exploit with rare uncertainty probes; CUSUM failure-rate gate detects
      silent regime flips and restarts O(n) recovery.
    """

    def __init__(
        self,
        n: int,
        noise_p: float = 0.12,
        gamma_flat: float = 0.99,
        W: float = 2.0,
        cusum_H: float = 3.0,
        fail_margin: float = 0.12,
        local_k: int = 8,
        explore_mult: float = 7.0,
        confidence_min: float = 0.55,
        online_cusum: bool = False,
    ) -> None:
        self.n = int(n)
        self.n_states = 1 << self.n
        self.noise_p = float(noise_p)
        self.W = float(W)
        self.local_k = int(local_k)
        self.explore_mult = float(explore_mult)
        self.confidence_min = float(confidence_min)

        # Bit-level linear twin (RLS)
        self.w = np.zeros(self.n)
        self.P = np.eye(self.n) * 6.0
        self.lam = 0.992

        # Evidential readout per bit
        self.bit_pos = np.zeros(self.n)
        self.bit_neg = np.zeros(self.n)

        # Flat arm evidence (helps n=4 base case; cheap for visited arms)
        self.arm_pos = np.zeros(self.n_states)
        self.arm_neg = np.zeros(self.n_states)
        self.gamma_flat = float(gamma_flat)

        self.est = 0
        self.mode = "explore"  # explore | local | exploit
        self.queue: List[Tuple[str, int]] = []
        self.local_stats: Dict[int, List[float]] = {}
        self.triggers = 0
        self.ok_streak = 0
        self.armed = False
        self.act_pos = 0.0
        self.act_neg = 0.0

        # Failure-rate CUSUM calibrated to stationary noise on the optimal arm
        self.fail_delta = float(noise_p + fail_margin)
        self.gate = CUSUMGate(
            delta=self.fail_delta,
            H=float(cusum_H),
            confidence_min=confidence_min,
            online_baseline=online_cusum,
            online_margin=fail_margin,
        )
        # Use raw failure indicators via observe(K=fail, belief=...)
        self._start_explore(seed=0)

    @property
    def cusum(self) -> float:
        return self.gate.S

    def bit_opinions(self) -> tuple:
        return opinions_from_counts(self.bit_pos, self.bit_neg, W=self.W)

    def _sync_bits_from_est(self) -> None:
        for i in range(self.n):
            bit = (self.est >> i) & 1
            mag = max(0.8, abs(self.w[i]) * 5.0 + 1.0)
            if bit == 1:
                self.bit_pos[i], self.bit_neg[i] = mag, 0.05
            else:
                self.bit_pos[i], self.bit_neg[i] = 0.05, mag

    def _rls_est(self) -> int:
        return int(sum((1 if self.w[i] > 0 else 0) << i for i in range(self.n)))

    def _start_explore(self, seed: int = 0) -> None:
        self.mode = "explore"
        self.armed = False
        self.ok_streak = 0
        self.gate.reset()
        self.queue.clear()
        rng = np.random.default_rng(seed + 13 * self.n + 7 * self.triggers)

        budget = int(self.explore_mult * self.n)
        # Classic Afa base (n=4): full descending-Hamming XOR sweep from anchor
        if self.n <= 4:
            anchor = self.est
            for mask in afa_masks(self.n):
                self.queue.append(("play", anchor ^ mask))
            budget = max(0, budget - len(self.queue))

        # Structured polarity + single-bit probes
        full = (1 << self.n) - 1
        for base in (self.est ^ full, self.est):
            for i in range(self.n):
                self.queue.append(("play", base))
                self.queue.append(("play", base ^ (1 << i)))
        # Random / TS fillers up to budget
        while len(self.queue) < budget + (self.n + 1) * 2:
            self.queue.append(("play", int(rng.integers(self.n_states))))

    def _start_local(self) -> None:
        self.est = self._rls_est()
        # Prefer flat-evidential champion if it has strong evidence
        if self.n_states <= 64:
            denom = self.arm_pos + self.arm_neg + self.W
            proj = self.arm_pos / denom + 0.5 * (self.W / denom)
            flat_best = int(np.argmax(proj))
            if (self.arm_pos[flat_best] + self.arm_neg[flat_best]) >= 3.0:
                # blend: if flat_best is near RLS est, trust flat
                if hamming_weight(flat_best ^ self.est) <= 2:
                    self.est = flat_best

        self.mode = "local"
        self.local_stats = {}
        self.queue.clear()
        for a in hamming_ball1(self.est, self.n):
            self.local_stats[a] = []
            for _ in range(self.local_k):
                self.queue.append(("local", a))

    def greedy(self) -> int:
        return int(self.est)

    def select(self, rng: np.random.Generator) -> int:
        if self.queue:
            kind, a = self.queue.pop(0)
            self._cur = (kind, a)
            if kind == "play" and self.mode == "explore":
                # Thompson sample an action from the current bit posterior
                if rng.random() < 0.55:
                    ws = self.w + rng.normal(
                        0.0, np.sqrt(np.maximum(np.diag(self.P), 1e-6))
                    )
                    a = int(sum((1 if ws[i] > 0 else 0) << i for i in range(self.n)))
                    self._cur = (kind, a)
            return int(a)

        if self.mode == "explore":
            self._start_local()
            return self.select(rng)

        if self.mode == "local":
            best_a, best_m = self.est, -1e18
            for a, rs in self.local_stats.items():
                if not rs:
                    continue
                m = float(np.mean(rs))
                if m > best_m:
                    best_m = m
                    best_a = a
            self.est = int(best_a)
            for i in range(self.n):
                bit = (self.est >> i) & 1
                mag = abs(self.w[i]) + 0.45
                self.w[i] = mag if bit == 1 else -mag
            self._sync_bits_from_est()
            self.mode = "exploit"
            self.ok_streak = 0
            self.armed = False
            self.gate.reset()
            self._cur = None
            return self.est

        self._cur = None
        if rng.random() < 0.025:
            i = int(np.argmin(np.abs(self.w)))
            return int(self.est ^ (1 << i))
        return int(self.est)

    def _rls_update(self, a: int, r: float) -> float:
        feat = action_to_pm1(a, self.n) / float(self.n)
        self.P = self.P / self.lam
        Pf = self.P @ feat
        k = Pf / (1.0 + float(feat @ Pf))
        pred = float(self.w @ feat)
        err = float(r) - pred
        self.w = self.w + k * err
        self.P = self.P - np.outer(k, feat) @ self.P
        return err

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        cur = getattr(self, "_cur", None)
        if cur and cur[0] == "local":
            self.local_stats.setdefault(int(a), []).append(float(r))

        err = self._rls_update(a, r)

        # Flat arm evidence
        self.arm_pos *= self.gamma_flat
        self.arm_neg *= self.gamma_flat
        if r > 0:
            self.arm_pos[a] += 1.0
        else:
            self.arm_neg[a] += 1.0

        self.act_pos *= 0.985
        self.act_neg *= 0.985
        if r > 0:
            self.act_pos += 1.0
        else:
            self.act_neg += 1.0
        denom = self.act_pos + self.act_neg + self.W
        b_a = self.act_pos / denom

        if self.mode == "exploit":
            if a == self.est and r > 0:
                self.ok_streak += 1
            elif a == self.est and r < 0:
                self.ok_streak = max(0, self.ok_streak - 1)
            if self.ok_streak >= 8:
                self.armed = True

            if self.armed and a == self.est:
                fail = 1.0 if r < 0 else 0.0
                # Feed failure indicator as conflict mass into CUSUM
                fired = self.gate.observe(fail, belief=max(b_a, 0.56))
                if fired:
                    self.triggers += 1
                    self.w *= 0.12
                    self.P = np.eye(self.n) * 6.0
                    self.act_pos = 0.0
                    self.act_neg = 0.0
                    self.arm_pos *= 0.15
                    self.arm_neg *= 0.15
                    self._start_explore(seed=self.triggers * 17)


# Back-compat aliases matching the prototype naming
Evidential3LayerAgent = FlatEvidentialExplorer
FlatEvidentialPerm = FlatEvidentialExplorer
