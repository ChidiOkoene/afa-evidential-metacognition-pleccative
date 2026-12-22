"""Non-stationary bandit environments for Afa metacognition benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np


def hamming(a: int, b: int) -> int:
    return int(bin(int(a) ^ int(b)).count("1"))


DIST_PROBS_V2: Dict[int, float] = {0: 0.85, 1: 0.62, 2: 0.38, 3: 0.22, 4: 0.10}


@dataclass
class Regime:
    good: int
    ambig: List[int]
    probs: np.ndarray


def make_flat_schedule(
    rng: np.random.Generator,
    n_rules: int = 16,
    t_steps: int = 600,
    flip_interval: int = 120,
    p_good: float = 0.85,
    p_bad: float = 0.15,
    p_ambig: float = 0.50,
    n_ambig: int = 2,
) -> List[Regime]:
    """v1 flat multi-regime schedule with contradictory 50/50 decoys."""
    n_regimes = t_steps // flip_interval
    regimes: List[Regime] = []
    prev_good = -1
    for _ in range(n_regimes):
        candidates = [i for i in range(n_rules) if i != prev_good]
        good = int(rng.choice(candidates))
        prev_good = good
        rest = [i for i in range(n_rules) if i != good]
        ambig = list(rng.choice(rest, size=min(n_ambig, len(rest)), replace=False))
        probs = np.full(n_rules, p_bad, dtype=float)
        probs[good] = p_good
        for a in ambig:
            probs[a] = p_ambig
        regimes.append(Regime(good=good, ambig=list(map(int, ambig)), probs=probs))
    return regimes


def make_hamming_schedule(
    rng: np.random.Generator,
    n_rules: int = 16,
    t_steps: int = 600,
    flip_interval: int = 120,
    mode: Literal["structured", "uniform"] = "structured",
    dist_probs: Optional[Dict[int, float]] = None,
    n_ambig: int = 2,
) -> List[Regime]:
    """v2 structured Hamming-distance reward schedule."""
    if dist_probs is None:
        dist_probs = DIST_PROBS_V2
    n_regimes = t_steps // flip_interval
    regimes: List[Regime] = []
    good = int(rng.integers(n_rules))
    for i in range(n_regimes):
        if i > 0:
            if mode == "structured":
                cands = [x for x in range(n_rules) if hamming(x, good) >= 3]
                good = int(rng.choice(cands))
            else:
                cands = [x for x in range(n_rules) if x != good]
                good = int(rng.choice(cands))
        probs = np.array(
            [dist_probs[hamming(x, good)] for x in range(n_rules)], dtype=float
        )
        rest = [x for x in range(n_rules) if x != good]
        ambig = list(rng.choice(rest, size=min(n_ambig, len(rest)), replace=False))
        for a in ambig:
            probs[a] = 0.50
        regimes.append(Regime(good=good, ambig=list(map(int, ambig)), probs=probs))
    return regimes


def make_scaling_schedule(
    rng: np.random.Generator,
    n: int,
    t_steps: int = 600,
    flip_interval: int = 150,
) -> List[int]:
    """v3 F₂ⁿ schedule: silent flips that change at least half the bits."""
    n_states = 1 << n
    n_regimes = t_steps // flip_interval
    regimes: List[int] = []
    good = int(rng.integers(n_states))
    for i in range(n_regimes):
        if i > 0:
            cands = [
                x
                for x in range(n_states)
                if hamming(x, good) >= max(2, n // 2)
            ]
            good = int(rng.choice(cands))
        regimes.append(good)
    return regimes


def reward_prob_linear(x: int, good: int, n: int, noise_p: float = 0.12) -> float:
    """P(+1 | x) = noise_p + (1 - 2 noise_p) · (1 - hamming(x, r*) / n)."""
    match_frac = 1.0 - (hamming(x, good) / float(n))
    return float(noise_p + (1.0 - 2.0 * noise_p) * match_frac)


def precompute_reward_table(
    rng: np.random.Generator,
    regimes: Sequence[Regime],
    t_steps: int,
    flip_interval: int,
) -> np.ndarray:
    """Precompute ±1 rewards for all (t, arm) pairs for paired comparisons."""
    n_rules = len(regimes[0].probs)
    table = np.zeros((t_steps, n_rules))
    for t in range(t_steps):
        probs = regimes[t // flip_interval].probs
        table[t] = np.where(rng.random(n_rules) < probs, 1.0, -1.0)
    return table


def sample_reward(rng: np.random.Generator, p: float) -> float:
    return 1.0 if rng.random() < p else -1.0


@dataclass
class StationaryEnv:
    """Stationary Hamming / linear-reward environment (0 flips) for false-alarm checks."""

    n: int
    good: int
    noise_p: float = 0.12
    kind: Literal["linear", "hamming_v2"] = "linear"

    def prob(self, a: int) -> float:
        if self.kind == "linear":
            return reward_prob_linear(a, self.good, self.n, noise_p=self.noise_p)
        probs = DIST_PROBS_V2[hamming(a, self.good)]
        return float(probs)

    def step(self, rng: np.random.Generator, a: int) -> float:
        return sample_reward(rng, self.prob(a))


def make_cyclic_c3_schedule(
    t_steps: int = 600,
    flip_interval: int = 100,
    p_good: float = 0.85,
    p_next: float = 0.45,
    p_prev: float = 0.15,
    start_phase: int = 0,
) -> List[Regime]:
    """3-way cyclic / rock-paper-scissors regime schedule with exact C₃ symmetry.

    Arms ``{0,1,2}`` sit 120° apart. Optimal phase advances ``0→1→2→0`` each
    flip. Reward landscape is circulant: at phase ``φ``,

    - arm ``φ``       → ``p_good`` (beats the environment),
    - arm ``(φ+1)%3`` → ``p_next`` (neutral / decoy),
    - arm ``(φ+2)%3`` → ``p_prev`` (loses to the environment).

    This is the regime where a ``μ₃`` / Indicative-Zero router that rotates by
    ``ω`` matches the generative process, unlike unstructured 1D bandits.
    """
    n_regimes = t_steps // flip_interval
    regimes: List[Regime] = []
    phase = int(start_phase) % 3
    for _ in range(n_regimes):
        probs = np.zeros(3, dtype=float)
        probs[phase] = p_good
        probs[(phase + 1) % 3] = p_next
        probs[(phase + 2) % 3] = p_prev
        regimes.append(
            Regime(good=phase, ambig=[(phase + 1) % 3], probs=probs)
        )
        phase = (phase + 1) % 3
    return regimes


def recovery_time(correct_seq: np.ndarray, start: int, horizon: int, window: int = 10, thresh: float = 0.8) -> int:
    """First offset after a flip where rolling accuracy reaches ``thresh``."""
    for offset in range(horizon - window):
        if np.mean(correct_seq[start + offset : start + offset + window]) >= thresh:
            return int(offset)
    return int(horizon)
