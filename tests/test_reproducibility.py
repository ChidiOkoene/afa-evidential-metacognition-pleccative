"""Fixed-seed reproducibility across environments and agents."""

from __future__ import annotations

import numpy as np

from afa_metacog.baselines import DiscountedTSAgent, EpsGreedyAgent
from afa_metacog.environments import (
    make_flat_schedule,
    make_hamming_schedule,
    make_scaling_schedule,
    precompute_reward_table,
    reward_prob_linear,
)
from afa_metacog.explorer import BitFactorizedAfaAgent, FlatEvidentialExplorer


def _run_flat_episode(seed: int) -> np.ndarray:
    env_rng = np.random.default_rng(1000 + seed)
    regimes = make_flat_schedule(env_rng, 16, 120, 60)
    table = precompute_reward_table(env_rng, regimes, 120, 60)
    ag = FlatEvidentialExplorer(4, explorer="afa_xor", gate="ema")
    ag_rng = np.random.default_rng(5000 + seed)
    actions = []
    for t in range(120):
        a = ag.select(ag_rng)
        ag.update(a, table[t, a], ag_rng)
        actions.append(a)
    return np.asarray(actions)


def test_flat_schedule_reproducible():
    a = make_flat_schedule(np.random.default_rng(7), 16, 120, 60)
    b = make_flat_schedule(np.random.default_rng(7), 16, 120, 60)
    assert [r.good for r in a] == [r.good for r in b]
    assert all(np.allclose(ra.probs, rb.probs) for ra, rb in zip(a, b))


def test_hamming_and_scaling_schedules_reproducible():
    h1 = make_hamming_schedule(np.random.default_rng(3), mode="structured")
    h2 = make_hamming_schedule(np.random.default_rng(3), mode="structured")
    assert [r.good for r in h1] == [r.good for r in h2]
    s1 = make_scaling_schedule(np.random.default_rng(9), n=6)
    s2 = make_scaling_schedule(np.random.default_rng(9), n=6)
    assert s1 == s2


def test_agent_trajectory_reproducible():
    assert np.array_equal(_run_flat_episode(0), _run_flat_episode(0))
    assert not np.array_equal(_run_flat_episode(0), _run_flat_episode(1))


def test_baselines_and_bit_agent_reproducible():
    def episode(ctor, seed: int) -> list:
        rng = np.random.default_rng(seed)
        env = np.random.default_rng(seed + 99)
        ag = ctor()
        out = []
        good = 0b0101
        for _ in range(40):
            a = ag.select(rng)
            r = 1.0 if env.random() < reward_prob_linear(a, good, 4) else -1.0
            if hasattr(ag, "gate") or isinstance(ag, BitFactorizedAfaAgent):
                ag.update(a, r, rng)
            else:
                ag.update(a, r)
            out.append(a)
        return out

    assert episode(lambda: EpsGreedyAgent(16), 1) == episode(lambda: EpsGreedyAgent(16), 1)
    assert episode(lambda: DiscountedTSAgent(16, gamma=0.9), 2) == episode(
        lambda: DiscountedTSAgent(16, gamma=0.9), 2
    )
    assert episode(lambda: BitFactorizedAfaAgent(4, cusum_H=99.0), 3) == episode(
        lambda: BitFactorizedAfaAgent(4, cusum_H=99.0), 3
    )
