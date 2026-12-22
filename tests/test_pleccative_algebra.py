"""Algebraic axiom suite: 1D Y-ray vs Indicative-Zero vs μ₃ vs (b,d,u) simplex."""

from __future__ import annotations

import numpy as np
import pytest

from afa_metacog.evidential import opinions_from_counts, project_1d
from afa_metacog.pleccative import (
    ARMS,
    OMEGA,
    OMEGA2,
    BranchingResult,
    NaiveYRay,
    PleccativeNumber,
    TriadicPhasor,
    ZeroHub,
    cyclic_c3_policy,
    next_arm_c3,
    pleccative_to_phasor,
    simplex_from_masses,
    simplex_readout_pi,
    superposition_policy,
)


# ===========================================================================
# 1. Naive 1D / snap-Y 3-ray — concrete counterexamples
# ===========================================================================


class TestNaiveYRayBreaks:
    def test_associativity_counterexample_requested(self):
        """``(-3 + 5) + |4 ≠ -3 + (5 + |4)`` under naive vector-add + ray-snap."""
        a = NaiveYRay("-", 3.0)
        b = NaiveYRay("+", 5.0)
        c = NaiveYRay("|", 4.0)

        left = (a + b) + c
        right = a + (b + c)
        # Empirically: left lands on | (~2.25), right on + (1.5)
        assert left.arm == "|"
        assert right.arm == "+"
        assert abs(left.mag - right.mag) > 0.5
        assert (left.arm, round(left.mag, 6)) != (right.arm, round(right.mag, 6))

    def test_bar_annihilated_on_signed_line(self):
        """1D collapse ``|→0`` erases neutrality (phantom zero / identity failure)."""
        assert NaiveYRay("|", 4.0).to_1d() == 0.0
        x = NaiveYRay("+", 7.0)
        assert x.to_1d() + NaiveYRay("|", 4.0).to_1d() == x.to_1d()
        # Scalar path on the line destroys |; ray scaling preserves it
        assert (3.0 * NaiveYRay("|", 4.0).to_1d()) == 0.0
        scaled = 3.0 * NaiveYRay("|", 4.0)
        assert scaled.arm == "|" and scaled.mag == pytest.approx(12.0)

    def test_commutativity_holds_for_snap_add_but_bar_lost_in_1d_product(self):
        a = NaiveYRay("+", 2.0)
        b = NaiveYRay("-", 5.0)
        assert (a + b).arm == (b + a).arm
        assert abs((a + b).mag - (b + a).mag) < 1e-12
        # 1D product forgets |
        assert (NaiveYRay("|", 3.0) * NaiveYRay("+", 2.0)).mag == pytest.approx(0.0)


# ===========================================================================
# 2. PleccativeNumber + ZeroHub + intentional logic
# ===========================================================================


class TestPleccativeZeroHub:
    def test_bound_dest_routes_overshoot(self):
        """-4 + 8 with bound dest='+' → land on + with mag 4."""
        hub = ZeroHub()
        a = PleccativeNumber("-", 4.0, dest="+")
        b = PleccativeNumber("+", 8.0, dest="+")
        result = ZeroHub.add(a, b, hub=hub)
        assert isinstance(result, PleccativeNumber)
        assert result.arm == "+"
        assert result.mag == pytest.approx(4.0)
        assert result.dest == "+"
        tr = hub.last_trace()
        assert tr is not None and tr.crossed_zero
        assert tr.overshoot == pytest.approx(4.0)

    def test_bound_dest_minus(self):
        a = PleccativeNumber("+", 3.0, dest="-")
        b = PleccativeNumber("-", 10.0, dest="-")
        result = a + b
        assert isinstance(result, PleccativeNumber)
        assert result.arm == "-"
        assert result.mag == pytest.approx(7.0)

    def test_exploratory_dest_returns_branching(self):
        """dest='?' must NOT silently collapse -4+8 → +4."""
        hub = ZeroHub(exploratory_policy=superposition_policy)
        a = PleccativeNumber("-", 4.0, dest="?")
        b = PleccativeNumber("+", 8.0, dest="?")
        result = ZeroHub.add(a, b, hub=hub)
        assert isinstance(result, BranchingResult)
        assert result.magnitude == pytest.approx(4.0)
        assert set(result.candidates) == set(ARMS)

    def test_exploratory_cyclic_policy(self):
        hub = ZeroHub(exploratory_policy=cyclic_c3_policy)
        a = PleccativeNumber("-", 4.0, dest="?")
        b = PleccativeNumber("+", 8.0, dest="?")
        result = ZeroHub.add(a, b, hub=hub)
        # Survivor arm is '+'; C₃ next of '+' is '|'
        assert isinstance(result, PleccativeNumber)
        assert result.arm == "|"
        assert result.mag == pytest.approx(4.0)

    def test_same_arm_add_associative_and_commutative(self):
        x = PleccativeNumber("+", 1.0, dest="+")
        y = PleccativeNumber("+", 2.0, dest="+")
        z = PleccativeNumber("+", 3.0, dest="+")
        left = (x + y) + z
        right = x + (y + z)
        assert isinstance(left, PleccativeNumber) and isinstance(right, PleccativeNumber)
        assert left == right
        assert (x + y) == (y + x)

    def test_cross_arm_add_requires_routing_state(self):
        """Cross-arm laws are well-defined only given dest / hub policy."""
        a = PleccativeNumber("-", 4.0, dest="?")
        b = PleccativeNumber("+", 8.0, dest="?")
        c = PleccativeNumber("|", 1.0, dest="?")
        # Without collapsing BranchingResult, further + is not a closed PleccativeNumber
        mid = a + b
        assert isinstance(mid, BranchingResult)
        # Bound dest restores closure
        closed = PleccativeNumber("-", 4.0, dest="+") + PleccativeNumber("+", 8.0, dest="+")
        assert isinstance(closed, PleccativeNumber)
        assert closed.arm == "+"

    def test_exact_cancel_to_hub(self):
        a = PleccativeNumber("+", 5.0, dest="?")
        b = PleccativeNumber("-", 5.0, dest="?")
        z = a + b
        assert isinstance(z, PleccativeNumber)
        assert z.is_zero

    def test_multiply_and_divide_rules(self):
        a = PleccativeNumber("+", 3.0, dest="+")
        b = PleccativeNumber("-", 2.0, dest="+")
        p = a * b
        assert p.arm == "-" and p.mag == pytest.approx(6.0)
        q = a * PleccativeNumber("|", 2.0)
        assert q.arm == "|"
        d = p / b
        assert d.arm == "+" and d.mag == pytest.approx(3.0)

    def test_scale_and_negate(self):
        a = PleccativeNumber("|", 2.5, dest="?")
        assert (2 * a).mag == pytest.approx(5.0) and (2 * a).arm == "|"
        assert (-a).arm == "|"
        assert (-PleccativeNumber("+", 3.0)).arm == "-"

    def test_branching_collapse_helpers(self):
        br = BranchingResult(4.0, ARMS, source_arm="+")
        p = br.collapse("|")
        assert p.arm == "|" and p.mag == 4.0
        assert br.collapse_cyclic().arm == next_arm_c3("+")


# ===========================================================================
# 3. TriadicPhasor μ₃ / Eisenstein
# ===========================================================================


class TestTriadicPhasor:
    def test_cyclotomic_identity(self):
        s = TriadicPhasor.cyclotomic_sum()
        assert abs(s.to_complex()) < 1e-12
        assert s.coeffs() == (1.0, 1.0, 1.0)

    def test_closure_add_mul(self):
        x = TriadicPhasor(1.0, -0.5, 0.25)
        y = TriadicPhasor(0.0, 1.0, -1.0)
        assert isinstance(x + y, TriadicPhasor)
        assert isinstance(x * y, TriadicPhasor)

    def test_associativity_and_commutativity(self):
        x = TriadicPhasor(1.0, 2.0, 0.0)
        y = TriadicPhasor(0.0, 1.0, -1.0)
        z = TriadicPhasor(-0.5, 0.0, 0.5)
        assert ((x + y) + z).almost_equal(x + (y + z))
        assert (x + y).almost_equal(y + x)
        assert ((x * y) * z).almost_equal(x * (y * z), atol=1e-9)
        assert (x * y).almost_equal(y * x, atol=1e-9)

    def test_c3_rotational_symmetry(self):
        x = TriadicPhasor(2.0, -0.5, 0.0)
        r3 = x.rotate_c3().rotate_c3().rotate_c3()
        assert r3.almost_equal(x)
        w = TriadicPhasor.omega()
        assert abs(((w * w * w) - TriadicPhasor.one()).to_complex()) < 1e-12

    def test_complex_and_real_projection(self):
        assert abs(TriadicPhasor.one().to_complex() - 1.0) < 1e-12
        assert abs(TriadicPhasor.omega().to_complex() - OMEGA) < 1e-12
        assert abs(TriadicPhasor.omega2().to_complex() - OMEGA2) < 1e-12
        assert isinstance(TriadicPhasor.omega().to_real(), float)

    def test_normalized_section(self):
        t = TriadicPhasor(4.0, 1.0, 1.0).normalized()
        assert abs(t.a + t.b + t.c) < 1e-12

    def test_arm_embedding(self):
        assert pleccative_to_phasor(PleccativeNumber("+", 3.0)).almost_equal(
            TriadicPhasor(3.0, 0.0, 0.0)
        )


# ===========================================================================
# 4. Evidential (b,d,u) simplex
# ===========================================================================


class TestEvidentialSimplexAxioms:
    def test_simplex_invariant(self):
        b, d, u = opinions_from_counts(3.0, 1.0, W=2.0)
        assert float(b) + float(d) + float(u) == pytest.approx(1.0)
        assert float(b) >= 0 and float(d) >= 0 and float(u) >= 0

    def test_nonnegativity_many(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            pos = rng.random(5) * 10
            neg = rng.random(5) * 10
            b, d, u = opinions_from_counts(pos, neg, W=2.0)
            assert np.all(b >= 0) and np.all(d >= 0) and np.all(u >= 0)
            assert np.allclose(b + d + u, 1.0)

    def test_readout_pi_preserves_neutrality_magnitude(self):
        """π(b,d,u)=b-d is orthogonal to u: pure u → π=0; equal b,d → π=0."""
        assert simplex_readout_pi(1.0, 0.0, 0.0) == pytest.approx(1.0)
        assert simplex_readout_pi(0.0, 0.0, 1.0) == pytest.approx(0.0)
        assert simplex_readout_pi(0.2, 0.2, 0.6) == pytest.approx(0.0)
        b, d, u = 0.5, 0.1, 0.4
        assert simplex_readout_pi(b, d, u) == pytest.approx(0.4)
        assert project_1d(b, d, u) == pytest.approx(0.5 + 0.5 * 0.4)

    def test_simplex_from_masses_normalizes(self):
        b, d, u = simplex_from_masses(2.0, 1.0, 1.0)
        assert b + d + u == pytest.approx(1.0)


def test_axiom_comparison_summary_shapes():
    pn = PleccativeNumber("-", 4.0, dest="+") + PleccativeNumber("+", 8.0, dest="+")
    assert isinstance(pn, PleccativeNumber) and pn.arm == "+"
    tp = TriadicPhasor.one() + TriadicPhasor.omega() + TriadicPhasor.omega2()
    assert abs(tp.to_complex()) < 1e-12
    b, d, u = opinions_from_counts(1.0, 1.0, W=2.0)
    assert abs(simplex_readout_pi(float(b), float(d), float(u))) < 1e-12
