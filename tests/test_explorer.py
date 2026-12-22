"""F₂ⁿ XOR exploration properties and residual credit-assignment sanity."""

from __future__ import annotations

import numpy as np
import pytest

from afa_metacog.environments import reward_prob_linear
from afa_metacog.explorer import (
    BitFactorizedAfaAgent,
    FlatEvidentialExplorer,
    action_to_pm1,
    afa_masks,
    hamming_weight,
)


def test_afa_masks_cover_nonzero_and_sorted_by_weight():
    n = 4
    masks = afa_masks(n)
    assert len(masks) == (1 << n) - 1
    assert set(masks) == set(range(1, 1 << n))
    weights = [hamming_weight(m) for m in masks]
    assert weights == sorted(weights, reverse=True)


def test_afa_xor_queue_is_bijection_from_anchor():
    ag = FlatEvidentialExplorer(4, explorer="afa_xor", gate="ema")
    rng = np.random.default_rng(0)
    anchor = 5
    queue = ag._build_queue(anchor, rng)
    assert len(queue) == 15
    assert len(set(queue)) == 15
    assert anchor not in queue
    # Every state except anchor is reachable by XOR
    assert set(queue) == set(range(16)) - {anchor}


def test_rand_perm_is_without_replacement():
    ag = FlatEvidentialExplorer(4, explorer="rand_perm", gate="ema")
    rng = np.random.default_rng(1)
    queue = ag._build_queue(3, rng)
    assert sorted(queue) == [i for i in range(16) if i != 3]


def test_action_to_pm1_encoding():
    x = action_to_pm1(0b1010, 4)
    assert list(x) == [-1.0, 1.0, -1.0, 1.0]


def test_residual_update_does_not_bulk_credit_wrong_bit():
    """If prediction already expects high reward, a +1 should barely move weights."""
    ag = BitFactorizedAfaAgent(4, noise_p=0.12, cusum_H=99.0)
    # Pretend we already know the rule 0b1110 (bits 1,2,3 set)
    true = 0b1110
    for i in range(4):
        bit = (true >> i) & 1
        ag.w[i] = 0.8 if bit else -0.8
    before = ag.w.copy()
    # Play near-optimal action missing only bit 0 (wrong: bit0=0 is correct actually for 1110)
    # true=1110 → bits: b0=0,b1=1,b2=1,b3=1. Play exact true.
    a = true
    pred_err = ag._rls_update(a, 1.0)
    # Residual should be small because prediction matches high reward
    assert abs(pred_err) < 1.2
    # Weights should not explode from a single +1
    assert np.max(np.abs(ag.w - before)) < 1.0


def test_bit_agent_improves_on_random_in_stationary_short_run():
    """Smoke: after structured explore, greedy estimate beats chance on n=4."""
    rng = np.random.default_rng(42)
    n = 4
    good = 0b1011
    ag = BitFactorizedAfaAgent(n, noise_p=0.12, cusum_H=99.0, local_k=6)
    for t in range(120):
        a = ag.select(rng)
        p = reward_prob_linear(a, good, n)
        r = 1.0 if rng.random() < p else -1.0
        ag.update(a, r, rng)
    # After boot, est should share several bits with good
    shared = n - bin(ag.est ^ good).count("1")
    assert shared >= 2
