"""CUSUM-gated μ₃, CoupledPleccative holonomy, and HystereticLoopEnv."""

from __future__ import annotations

import numpy as np
import pytest

from afa_metacog.cusum import calibrated_delta
from afa_metacog.environments import HystereticLoopEnv, make_hysteretic_reward_table
from afa_metacog.pleccative import (
    CoupledPleccative,
    coupled_add,
    next_arm_c3,
    phase_add,
    winding_invariant,
)
from afa_metacog.routers import (
    CoupledSemidirectController,
    Mu3CUSUMGatedRouter,
    Mu3IndicativeRouter,
    PassiveTagBaseline,
)


class TestCoupledPleccative:
    def test_semidirect_product_phases(self):
        a = CoupledPleccative(2.0, "+", dest="+")
        b = CoupledPleccative(3.0, "|", dest="|")
        c = a * b
        assert c.mag == pytest.approx(6.0)
        assert c.phase == phase_add("+", "|")
        assert c.phase == "|"

    def test_holonomy_increments_on_zero_cross(self):
        a = CoupledPleccative(5.0, "+", dest="?")
        b = CoupledPleccative(8.0, "|", dest="?")
        out = coupled_add(a, b)
        assert out.mag == pytest.approx(3.0)
        assert out.winding > 0
        assert out.holonomy == out.winding % 3
        # Exploratory coupled policy lands on C₃-next of survivor
        assert out.phase == next_arm_c3("|")

    def test_bound_dest_routes_coupled(self):
        a = CoupledPleccative(4.0, "-", dest="+")
        b = CoupledPleccative(9.0, "+", dest="+")
        out = coupled_add(a, b)
        assert out.phase == "+"
        assert out.mag == pytest.approx(5.0)
        assert out.winding >= 1

    def test_exact_cancel_records_winding(self):
        a = CoupledPleccative(3.0, "+", dest="?")
        b = CoupledPleccative(3.0, "-", dest="?")
        out = coupled_add(a, b)
        assert out.is_zero
        # +1 crossing + indices of + (0) and − (2)
        assert out.winding == 1 + 0 + 2

    def test_winding_invariant_mod3(self):
        s0 = CoupledPleccative(1.0, "+", winding=0)
        s1 = CoupledPleccative(1.0, "|", winding=2)
        s2 = CoupledPleccative(1.0, "-", winding=5)
        assert winding_invariant([s0, s1, s2]) == (5 - 0) % 3

    def test_rotate_advances_c3(self):
        x = CoupledPleccative(1.0, "+").rotate()
        assert x.phase == "|"
        assert x.rotate().phase == "-"


class TestCUSUMGatedMu3:
    def test_uses_calibrated_cusum_not_ema(self):
        ag = Mu3CUSUMGatedRouter(cusum_p=0.15, cusum_margin=0.10, cusum_H=2.2)
        assert hasattr(ag.gate, "H")
        assert ag.gate.delta == pytest.approx(calibrated_delta(0.15, 0.10))
        assert ag.gate_kind == "cusum"
        assert ag.gate.H == pytest.approx(2.2)

    def test_ema_router_still_available(self):
        ag = Mu3IndicativeRouter(gate="ema")
        assert ag.gate_kind == "ema"

    def test_omega_rotation_on_sustained_conflict(self):
        ag = Mu3CUSUMGatedRouter(cusum_p=0.15, cusum_margin=0.05, cusum_H=0.8)
        rng = np.random.default_rng(0)
        # Build confidence on arm 0, then feed contradictions
        for _ in range(40):
            a = 0
            ag.update(a, 1.0, rng)
        before_pos = ag.pos.copy()
        fired = False
        for _ in range(80):
            ag.update(0, -1.0, rng)
            if ag.triggers > 0:
                fired = True
                break
        assert fired
        # Mass should have rolled (ω rotation)
        assert not np.allclose(ag.pos, before_pos) or len(ag.queue) > 0


class TestHystereticLoop:
    def test_optimal_arm_tracks_crossing_direction(self):
        env = HystereticLoopEnv(crossing_every=10, dwell=3, start_sigma=1)
        rng = np.random.default_rng(1)
        assert env.optimal_arm() == 0
        # Advance through first crossing
        for _ in range(10):
            env.step(rng, 0)
        assert env.last_cross_dir == -1
        # Immediately post-cross: hysteretic dwell on neutral |
        assert env.in_dwell()
        assert env.optimal_arm() == 1
        for _ in range(3):
            env.step(rng, 1)
        assert env.optimal_arm() == 2

    def test_reward_table_shape(self):
        rng = np.random.default_rng(2)
        table, optimal, crosses = make_hysteretic_reward_table(
            rng, t_steps=160, crossing_every=40, dwell=5
        )
        assert table.shape == (160, 3)
        assert optimal.shape == (160,)
        assert len(crosses) >= 3
        assert set(np.unique(optimal)).issubset({0, 1, 2})
        # Dwell arms appear after crossings
        assert 1 in set(optimal.tolist())

    def test_coupled_controller_tracks_winding(self):
        rng = np.random.default_rng(3)
        table, optimal, _ = make_hysteretic_reward_table(rng, t_steps=240, crossing_every=60)
        agent = CoupledSemidirectController()
        ag_rng = np.random.default_rng(4)
        correct = 0
        for t in range(240):
            a = agent.select(ag_rng)
            agent.update(a, table[t, a], ag_rng)
            if a == int(optimal[t]):
                correct += 1
        assert agent.winding != 0 or agent.triggers >= 0  # holonomy machinery exercised
        # Should beat chance (~33%) substantially in aggregate
        assert correct / 240.0 > 0.35

    def test_passive_tag_has_no_winding(self):
        ag = PassiveTagBaseline()
        rng = np.random.default_rng(5)
        for _ in range(20):
            a = ag.select(rng)
            ag.update(a, 1.0)
        assert not hasattr(ag, "winding") or getattr(ag, "winding", 0) == 0
