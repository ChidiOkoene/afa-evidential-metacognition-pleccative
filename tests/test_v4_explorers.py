"""Walsh–Hadamard / hierarchical F₂⁴×F₂⁴ probes and RLS covariance reset."""

from __future__ import annotations

import numpy as np
import pytest

from afa_metacog.environments import reward_prob_linear
from afa_metacog.explorer import (
    HierarchicalAfaAgent,
    WalshHadamardAfaAgent,
    halfspace_pair,
    make_v4_scaling_agent,
    pm1_from_hadamard_row,
    sylvester_hadamard,
    walsh_masks,
)


def test_sylvester_hadamard_orthogonal():
    H = sylvester_hadamard(8)
    assert H.shape == (8, 8)
    # Rows are orthogonal: H H^T = n I
    G = H @ H.T
    assert np.allclose(G, 8 * np.eye(8))


def test_walsh_masks_cover_and_prefer_heavy():
    masks = walsh_masks(6)
    assert len(masks) == 63
    assert set(masks) == set(range(1, 64))
    # First mask should be high weight
    assert bin(masks[0]).count("1") >= bin(masks[-1]).count("1")


def test_halfspace_pair_xor():
    a0, a1 = halfspace_pair(0b1010, 0b0011)
    assert a0 == 0b1010
    assert a1 == 0b1001


def test_hadamard_row_encoding():
    row = np.array([1.0, -1.0, 1.0, -1.0])
    assert pm1_from_hadamard_row(row) == 0b0101


def test_rls_covariance_hard_reset_on_cusum():
    ag = WalshHadamardAfaAgent(4, noise_p=0.12, cusum_H=0.01)
    ag.mode = "exploit"
    ag.armed = True
    ag.est = 0
    ag.P = np.eye(4) * 0.01  # stale tight covariance
    ag.act_pos = 20.0
    ag.act_neg = 0.0
    # Force a failure on the estimate to fire CUSUM quickly
    for _ in range(30):
        ag._cur = None
        ag.update(0, -1.0)
        if ag.triggers > 0:
            break
    assert ag.triggers >= 1
    # Hard reset: diagonal back near p0_scale
    assert np.allclose(np.diag(ag.P), ag.p0_scale)
    assert ag.mode == "explore"


def test_hierarchical_only_for_n8_else_delegates():
    h4 = HierarchicalAfaAgent(n=4)
    assert h4._delegate is not None
    h8 = HierarchicalAfaAgent(n=8)
    assert h8._delegate is None
    assert h8.lo is not None and h8.hi is not None


def test_make_v4_factory():
    a6 = make_v4_scaling_agent(6)
    a8 = make_v4_scaling_agent(8)
    a8h = make_v4_scaling_agent(8, hierarchical=True)
    assert isinstance(a6, WalshHadamardAfaAgent)
    assert isinstance(a8, WalshHadamardAfaAgent)
    assert isinstance(a8h, HierarchicalAfaAgent)


def test_walsh_agent_learns_bits_n4():
    rng = np.random.default_rng(7)
    n = 4
    good = 0b1101
    ag = WalshHadamardAfaAgent(n, noise_p=0.12, cusum_H=99.0, local_k=6)
    for _ in range(140):
        a = ag.select(rng)
        p = reward_prob_linear(a, good, n)
        r = 1.0 if rng.random() < p else -1.0
        ag.update(a, r, rng)
    shared = n - bin(ag.est ^ good).count("1")
    assert shared >= 2
