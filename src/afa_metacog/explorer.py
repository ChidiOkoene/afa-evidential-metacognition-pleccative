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


# ---------------------------------------------------------------------------
# v4: Walsh–Hadamard half-space probes + hierarchical F₂⁴ × F₂⁴ Afa explorer
# ---------------------------------------------------------------------------


def sylvester_hadamard(order: int) -> np.ndarray:
    """Sylvester construction of a Hadamard matrix of size ``order`` (power of 2)."""
    if order < 1 or (order & (order - 1)) != 0:
        raise ValueError(f"Hadamard order must be a power of 2, got {order}")
    H = np.array([[1.0]])
    while H.shape[0] < order:
        H = np.block([[H, H], [H, -H]])
    return H


def walsh_masks(n: int) -> List[int]:
    """Linear functionals / Walsh characters on ``𝔽₂ⁿ`` as integer bit-masks.

    Ordered by descending Hamming weight so high-contrast half-spaces are
    probed first (≈1 bit of information per structured pull vs SNR-starved
    single-bit probes with ``Δp = (1-2p)/n``).
    """
    return afa_masks(n)


def halfspace_pair(center: int, mask: int) -> Tuple[int, int]:
    """Return representatives of the two affine half-spaces split by ``mask``."""
    return int(center), int(center ^ mask)


def pm1_from_hadamard_row(row: np.ndarray) -> int:
    """Encode a ±1 Hadamard/Walsh row as an action bit-string (1→1, -1→0)."""
    a = 0
    for i, v in enumerate(row):
        if v > 0:
            a |= 1 << i
    return int(a)


class WalshHadamardAfaAgent:
    """O(n) explorer using orthogonal Walsh–Hadamard half-space probes + residual RLS.

    Motivation
    ----------
    Single-bit contrastive probes are SNR-starved at large ``n``
    (``Δp = (1 - 2p) / n``). Testing a structured half-space of ``𝔽₂ⁿ`` per
    pull yields ≈1 bit of information independent of which coordinate is
    wrong. On CUSUM fire the RLS covariance is **hard-reset** to ``P₀ = c I``
    (clean restart — not a soft decay) so post-flip recovery does not fight
    stale second-moment geometry.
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
        explore_mult: float = 6.0,
        confidence_min: float = 0.55,
        p0_scale: float = 6.0,
    ) -> None:
        self.n = int(n)
        self.n_states = 1 << self.n
        self.noise_p = float(noise_p)
        self.W = float(W)
        self.local_k = int(local_k)
        self.explore_mult = float(explore_mult)
        self.confidence_min = float(confidence_min)
        self.p0_scale = float(p0_scale)

        self.w = np.zeros(self.n)
        self.P = np.eye(self.n) * self.p0_scale
        self.lam = 0.992

        self.bit_pos = np.zeros(self.n)
        self.bit_neg = np.zeros(self.n)
        self.arm_pos = np.zeros(self.n_states)
        self.arm_neg = np.zeros(self.n_states)
        self.gamma_flat = float(gamma_flat)

        self.est = 0
        self.mode = "explore"
        self.queue: List[Tuple[str, int]] = []
        self.local_stats: Dict[int, List[float]] = {}
        self.triggers = 0
        self.ok_streak = 0
        self.armed = False
        self.act_pos = 0.0
        self.act_neg = 0.0
        self.masks = walsh_masks(self.n)

        # Optional true Hadamard rows when n is a power of 2
        self.hadamard_actions: List[int] = []
        if self.n >= 1 and (self.n & (self.n - 1)) == 0:
            H = sylvester_hadamard(self.n)
            self.hadamard_actions = [pm1_from_hadamard_row(H[i]) for i in range(self.n)]

        self.fail_delta = float(noise_p + fail_margin)
        self.gate = CUSUMGate(
            delta=self.fail_delta,
            H=float(cusum_H),
            confidence_min=confidence_min,
        )
        self._start_explore(seed=0)

    @property
    def cusum(self) -> float:
        return self.gate.S

    def _rls_est(self) -> int:
        return int(sum((1 if self.w[i] > 0 else 0) << i for i in range(self.n)))

    def _sync_bits_from_est(self) -> None:
        for i in range(self.n):
            bit = (self.est >> i) & 1
            mag = max(0.8, abs(self.w[i]) * 5.0 + 1.0)
            if bit == 1:
                self.bit_pos[i], self.bit_neg[i] = mag, 0.05
            else:
                self.bit_pos[i], self.bit_neg[i] = 0.05, mag

    def _reset_rls_covariance(self) -> None:
        """Hard CUSUM-triggered RLS restart (clean second-moment geometry)."""
        self.P = np.eye(self.n) * self.p0_scale
        self.w *= 0.12

    def _start_explore(self, seed: int = 0) -> None:
        self.mode = "explore"
        self.armed = False
        self.ok_streak = 0
        self.gate.reset()
        self.queue.clear()
        rng = np.random.default_rng(seed + 19 * self.n + 11 * self.triggers)

        budget = int(self.explore_mult * self.n)
        # Half-space contrasts: for each Walsh mask, probe both sides of the cut
        # Prefer mid-weight masks first (already sorted desc; take a diverse set)
        mid = [m for m in self.masks if hamming_weight(m) >= max(1, self.n // 3)]
        probes = mid[: max(self.n * 2, 8)]
        for mask in probes:
            a0, a1 = halfspace_pair(self.est, mask)
            self.queue.append(("play", a0))
            self.queue.append(("play", a1))

        # Orthogonal Hadamard actions (when n is a power of 2)
        for a in self.hadamard_actions:
            self.queue.append(("play", int(a)))
            self.queue.append(("play", int(a ^ self.est)))

        # Classic Afa full sweep on the n≤4 base
        if self.n <= 4:
            for mask in afa_masks(self.n):
                self.queue.append(("play", self.est ^ mask))

        while len(self.queue) < budget + (self.n + 1) * 2:
            self.queue.append(("play", int(rng.integers(self.n_states))))

    def _start_local(self) -> None:
        self.est = self._rls_est()
        if self.n_states <= 64:
            denom = self.arm_pos + self.arm_neg + self.W
            proj = self.arm_pos / denom + 0.5 * (self.W / denom)
            flat_best = int(np.argmax(proj))
            if (self.arm_pos[flat_best] + self.arm_neg[flat_best]) >= 3.0:
                if hamming_weight(flat_best ^ self.est) <= 2:
                    self.est = flat_best
        self.mode = "local"
        self.local_stats = {}
        self.queue.clear()
        for a in hamming_ball1(self.est, self.n):
            self.local_stats[a] = []
            for _ in range(self.local_k):
                self.queue.append(("local", a))

    def select(self, rng: np.random.Generator) -> int:
        if self.queue:
            kind, a = self.queue.pop(0)
            self._cur = (kind, a)
            if kind == "play" and self.mode == "explore" and rng.random() < 0.40:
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
        if rng.random() < 0.03:
            # Uncertainty probe along weakest Walsh direction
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

        self._rls_update(a, r)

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
                fired = self.gate.observe(fail, belief=max(b_a, 0.56))
                if fired:
                    self.triggers += 1
                    self._reset_rls_covariance()
                    self.act_pos = 0.0
                    self.act_neg = 0.0
                    self.arm_pos *= 0.15
                    self.arm_neg *= 0.15
                    self._start_explore(seed=self.triggers * 23)


class HierarchicalAfaAgent:
    """Igbo *Afa*-inspired hierarchical explorer for ``n = 8`` as ``𝔽₂⁴ × 𝔽₂⁴``.

    The 256-state space factors into two classic 16-state Afa bases (low / high
    nibble). Each chunk is explored with Walsh–Hadamard + residual RLS; the
    composite estimate is ``est_lo | (est_hi << 4)``. For ``n ≠ 8`` this class
    delegates to :class:`WalshHadamardAfaAgent` so callers can use one interface
    across the scaling sweep.
    """

    CHUNK = 4

    def __init__(
        self,
        n: int = 8,
        noise_p: float = 0.12,
        cusum_H: float = 3.0,
        local_k: int = 8,
        explore_mult: float = 6.0,
        confidence_min: float = 0.55,
        p0_scale: float = 6.0,
        gamma_flat: float = 0.99,
        W: float = 2.0,
        fail_margin: float = 0.12,
    ) -> None:
        self.n = int(n)
        self.n_states = 1 << self.n
        self.noise_p = float(noise_p)
        self.W = float(W)
        self.gamma_flat = float(gamma_flat)
        self.p0_scale = float(p0_scale)
        self.triggers = 0
        self.est = 0
        self._cur: Optional[Tuple[str, int]] = None

        if self.n != 8:
            self._delegate: Optional[WalshHadamardAfaAgent] = WalshHadamardAfaAgent(
                n=self.n,
                noise_p=noise_p,
                cusum_H=cusum_H,
                local_k=local_k,
                explore_mult=explore_mult,
                confidence_min=confidence_min,
                p0_scale=p0_scale,
                gamma_flat=gamma_flat,
                W=W,
                fail_margin=fail_margin,
            )
            self.lo = None
            self.hi = None
            return

        self._delegate = None
        common = dict(
            noise_p=noise_p,
            cusum_H=cusum_H,
            local_k=local_k,
            explore_mult=explore_mult,
            confidence_min=confidence_min,
            p0_scale=p0_scale,
            gamma_flat=gamma_flat,
            W=W,
            fail_margin=fail_margin,
        )
        self.lo = WalshHadamardAfaAgent(n=self.CHUNK, **common)
        self.hi = WalshHadamardAfaAgent(n=self.CHUNK, **common)
        self.mode = "chunk_lo"  # chunk_lo | chunk_hi | compose | exploit
        self.queue: List[Tuple[str, int]] = []
        self.compose_stats: Dict[int, List[float]] = {}
        self.ok_streak = 0
        self.armed = False
        self.act_pos = 0.0
        self.act_neg = 0.0
        self.gate = CUSUMGate(
            delta=float(noise_p + fail_margin),
            H=float(cusum_H),
            confidence_min=confidence_min,
        )
        self.arm_pos = np.zeros(self.n_states)
        self.arm_neg = np.zeros(self.n_states)
        self._boot_chunks()

    def _compose_est(self) -> int:
        assert self.lo is not None and self.hi is not None
        return int((self.lo.est & 0xF) | ((self.hi.est & 0xF) << 4))

    def _boot_chunks(self) -> None:
        assert self.lo is not None and self.hi is not None
        self.mode = "chunk_lo"
        self.queue.clear()
        # Force both chunks into explore; we drive them with projected rewards
        self.lo._start_explore(seed=3 + self.triggers)
        self.hi._start_explore(seed=7 + self.triggers)
        # Interleave lo then hi explore pulls as full 8-bit actions
        for _ in range(max(len(self.lo.queue), len(self.hi.queue)) + 4):
            self.queue.append(("lo", 0))
            self.queue.append(("hi", 0))

    def select(self, rng: np.random.Generator) -> int:
        if self._delegate is not None:
            a = self._delegate.select(rng)
            self.est = self._delegate.est
            return a

        assert self.lo is not None and self.hi is not None

        if self.queue:
            kind, _ = self.queue.pop(0)
            if kind == "lo":
                lo_a = self.lo.select(rng)
                a = int((lo_a & 0xF) | ((self.hi.est & 0xF) << 4))
                self._cur = ("lo", a)
                return a
            if kind == "hi":
                hi_a = self.hi.select(rng)
                a = int((self.lo.est & 0xF) | ((hi_a & 0xF) << 4))
                self._cur = ("hi", a)
                return a
            if kind == "compose":
                a = int(_)
                self._cur = ("compose", a)
                return a

        if self.mode in ("chunk_lo", "chunk_hi"):
            # Chunks finished their queues — compose estimate and local-refine
            self.est = self._compose_est()
            self.mode = "compose"
            self.compose_stats = {}
            candidates = hamming_ball1(self.est, self.n)
            # Also try swapping each nibble against the other chunk's estimate
            candidates = list(
                dict.fromkeys(
                    candidates
                    + [
                        self.est,
                        (self.est & 0xF0) | (self.lo.est & 0xF),
                        (self.est & 0x0F) | ((self.hi.est & 0xF) << 4),
                    ]
                )
            )
            for a in candidates:
                self.compose_stats[a] = []
                for _ in range(6):
                    self.queue.append(("compose", a))
            return self.select(rng)

        if self.mode == "compose":
            best_a, best_m = self.est, -1e18
            for a, rs in self.compose_stats.items():
                if not rs:
                    continue
                m = float(np.mean(rs))
                if m > best_m:
                    best_m = m
                    best_a = a
            self.est = int(best_a)
            # Sync chunk estimates from composite
            self.lo.est = self.est & 0xF
            self.hi.est = (self.est >> 4) & 0xF
            self.mode = "exploit"
            self.ok_streak = 0
            self.armed = False
            self.gate.reset()
            self._cur = None
            return self.est

        self._cur = None
        if rng.random() < 0.03:
            i = int(rng.integers(self.n))
            return int(self.est ^ (1 << i))
        return int(self.est)

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        if self._delegate is not None:
            self._delegate.update(a, r, rng)
            self.est = self._delegate.est
            self.triggers = self._delegate.triggers
            return

        assert self.lo is not None and self.hi is not None
        cur = getattr(self, "_cur", None)

        self.arm_pos *= self.gamma_flat
        self.arm_neg *= self.gamma_flat
        if r > 0:
            self.arm_pos[a] += 1.0
        else:
            self.arm_neg[a] += 1.0

        if cur and cur[0] == "lo":
            lo_a = a & 0xF
            self.lo._cur = ("play", lo_a)
            self.lo.update(lo_a, r, rng)
        elif cur and cur[0] == "hi":
            hi_a = (a >> 4) & 0xF
            self.hi._cur = ("play", hi_a)
            self.hi.update(hi_a, r, rng)
        elif cur and cur[0] == "compose":
            self.compose_stats.setdefault(int(a), []).append(float(r))
            # Also gently update both chunks
            self.lo._rls_update(a & 0xF, r)
            self.hi._rls_update((a >> 4) & 0xF, r)
        else:
            # Exploit updates both chunk RLS with projected actions
            self.lo._rls_update(a & 0xF, r)
            self.hi._rls_update((a >> 4) & 0xF, r)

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
                fired = self.gate.observe(fail, belief=max(b_a, 0.56))
                if fired:
                    self.triggers += 1
                    self.lo._reset_rls_covariance()
                    self.hi._reset_rls_covariance()
                    self.act_pos = 0.0
                    self.act_neg = 0.0
                    self.arm_pos *= 0.15
                    self.arm_neg *= 0.15
                    self._boot_chunks()


def make_v4_scaling_agent(
    n: int,
    noise_p: float = 0.12,
    cusum_H: float = 3.0,
    local_k: int = 8,
    hierarchical: bool = False,
) -> WalshHadamardAfaAgent | HierarchicalAfaAgent:
    """Factory for v4 scalers.

    Default: Walsh–Hadamard half-space probes for all ``n``. Pass
    ``hierarchical=True`` (typically with ``n=8``) for the Igbo *Afa*
    ``𝔽₂⁴ × 𝔽₂⁴`` chunked explorer.
    """
    if hierarchical:
        return HierarchicalAfaAgent(
            n=n,
            noise_p=noise_p,
            cusum_H=cusum_H,
            local_k=local_k,
            explore_mult=6.0,
        )
    return WalshHadamardAfaAgent(
        n=n,
        noise_p=noise_p,
        cusum_H=cusum_H,
        local_k=local_k if n <= 6 else max(local_k, 10),
        explore_mult=7.0 if n <= 4 else 6.5,
    )
