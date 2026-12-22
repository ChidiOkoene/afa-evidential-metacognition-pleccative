"""1D non-stationary bandit baselines for fair comparison."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


class EpsGreedyAgent:
    """Constant step-size ε-greedy (non-stationary capable)."""

    def __init__(self, n_arms: int, eps: float = 0.1, alpha: float = 0.25) -> None:
        self.n_arms = int(n_arms)
        self.eps = float(eps)
        self.alpha = float(alpha)
        self.q = np.zeros(self.n_arms)

    def select(self, rng: np.random.Generator) -> int:
        if rng.random() < self.eps:
            return int(rng.integers(self.n_arms))
        m = np.max(self.q)
        return int(rng.choice(np.flatnonzero(np.isclose(self.q, m))))

    def update(self, a: int, r: float) -> None:
        self.q[a] += self.alpha * (r - self.q[a])


class UCB1Agent:
    """Classic stationary UCB1."""

    def __init__(self, n_arms: int, c: float = 1.0) -> None:
        self.n_arms = int(n_arms)
        self.c = float(c)
        self.q = np.zeros(self.n_arms)
        self.n = np.zeros(self.n_arms)
        self.t = 0

    def select(self, rng: np.random.Generator) -> int:
        self.t += 1
        unvisited = np.flatnonzero(self.n == 0)
        if len(unvisited) > 0:
            return int(rng.choice(unvisited))
        ucb = self.q + self.c * np.sqrt(np.log(self.t) / self.n)
        return int(np.argmax(ucb))

    def update(self, a: int, r: float) -> None:
        self.n[a] += 1
        self.q[a] += (r - self.q[a]) / self.n[a]


class SlidingWindowUCB:
    """Non-stationary UCB restricted to a recent sliding window."""

    def __init__(self, n_arms: int, window: int = 50, c: float = 1.0) -> None:
        self.n_arms = int(n_arms)
        self.window = int(window)
        self.c = float(c)
        self.history: List[Tuple[int, float]] = []

    def select(self, rng: np.random.Generator) -> int:
        recent = self.history[-self.window :]
        counts = np.zeros(self.n_arms)
        sums = np.zeros(self.n_arms)
        for a, r in recent:
            counts[a] += 1
            sums[a] += r
        unvisited = np.flatnonzero(counts == 0)
        if len(unvisited) > 0:
            return int(rng.choice(unvisited))
        t_eff = max(len(recent), 1)
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        ucb = means + self.c * np.sqrt(np.log(t_eff + 1.0) / counts)
        return int(np.argmax(ucb))

    def update(self, a: int, r: float) -> None:
        self.history.append((int(a), float(r)))


class DiscountedTSAgent:
    """Discounted Thompson Sampling (Beta-Bernoulli) for non-stationary bandits."""

    def __init__(self, n_arms: int, gamma: float = 0.99) -> None:
        self.n_arms = int(n_arms)
        self.gamma = float(gamma)
        self.alpha = np.ones(self.n_arms)
        self.beta = np.ones(self.n_arms)

    def select(self, rng: np.random.Generator) -> int:
        samples = rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, a: int, r: float) -> None:
        self.alpha = 1.0 + self.gamma * (self.alpha - 1.0)
        self.beta = 1.0 + self.gamma * (self.beta - 1.0)
        if r > 0:
            self.alpha[a] += 1.0
        else:
            self.beta[a] += 1.0


def tune_discounted_ts_gamma(
    make_episode: Callable[[float, int], float],
    gammas: Optional[Sequence[float]] = None,
    n_tune_seeds: int = 25,
) -> float:
    """Return the γ with highest mean optimal accuracy over ``n_tune_seeds``."""
    if gammas is None:
        gammas = [0.85, 0.90, 0.93, 0.96, 0.98]
    best_g, best_acc = float(gammas[0]), -1.0
    for g in gammas:
        accs = [make_episode(float(g), seed) for seed in range(n_tune_seeds)]
        mean_acc = float(np.mean(accs))
        if mean_acc > best_acc:
            best_acc = mean_acc
            best_g = float(g)
    return best_g
