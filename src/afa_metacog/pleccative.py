"""Pleccative Arithmetic, Indicative Zero, and Intentional Logic.

Three related structures for triadic (120°) reasoning:

1. **``PleccativeNumber(arm, mag, dest)``** — a 3-ray Y-shaped number on arms
   ``{'+', '-', '|'}`` with intentional destination ``dest ∈ {'+', '-', '|', '?'}``.
   ``dest='?'`` is open / exploratory intention (does not pre-commit the end).

2. **``ZeroHub`` (Indicative Zero)** — treats ``0`` as a 3-way routing hub rather
   than a scalar annihilator. Crossing zero inspects ``dest``:
   - bound ``dest`` → route overshoot onto that arm;
   - ``dest='?'`` → preserve exploratory indeterminacy (branching / superposition
     or a pluggable routing policy), never silently collapse.

3. **``TriadicPhasor`` (μ₃ / Eisenstein lift)** — exact 3-way symmetric numbers
   ``a + bω + cω²`` with ``ω = e^{i 2π/3}`` and ``1 + ω + ω² = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

Arm = Literal["+", "-", "|"]
Dest = Literal["+", "-", "|", "?"]

ARMS: Tuple[Arm, ...] = ("+", "-", "|")
BOUND_DESTS: Tuple[Arm, ...] = ("+", "-", "|")

# Eisenstein / μ₃ primitive root of unity
OMEGA = np.exp(2j * np.pi / 3)  # ω
OMEGA2 = OMEGA * OMEGA  # ω²


def _validate_arm(arm: str) -> Arm:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    return arm  # type: ignore[return-value]


def _validate_dest(dest: str) -> Dest:
    if dest not in ("+", "-", "|", "?"):
        raise ValueError(f"dest must be one of {{'+','-','|','?'}}, got {dest!r}")
    return dest  # type: ignore[return-value]


def opposite_arm(arm: Arm) -> Arm:
    """Canonical opposition on the Y: + ↔ −; | is self-dual under 180° fold."""
    if arm == "+":
        return "-"
    if arm == "-":
        return "+"
    return "|"


def next_arm_c3(arm: Arm) -> Arm:
    """Cyclic C₃ rotation: + → | → − → +."""
    order = {"+": "|", "|": "-", "-": "+"}
    return order[arm]  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------


@dataclass
class RouteTrace:
    """Inspection record for a ZeroHub crossing."""

    op: str
    left: "PleccativeNumber"
    right: "PleccativeNumber"
    crossed_zero: bool
    dest_used: Dest
    overshoot: float
    result: Union["PleccativeNumber", "BranchingResult"]
    note: str = ""


@dataclass(frozen=True)
class BranchingResult:
    """Unresolved exploratory outcome when ``dest='?'`` crosses the Indicative Zero.

    Carries a superposition of candidate arm landings rather than silently
    collapsing to a single ray (the scalar ``-4 + 8 = +4`` failure mode).
    """

    magnitude: float
    candidates: Tuple[Arm, ...]
    source_arm: Arm
    policy: str = "superposition"
    dest: Dest = "?"

    def collapse(self, arm: Arm) -> "PleccativeNumber":
        if arm not in self.candidates:
            raise ValueError(f"arm {arm!r} not in candidates {self.candidates}")
        return PleccativeNumber(arm, self.magnitude, dest="?")

    def collapse_cyclic(self) -> "PleccativeNumber":
        """Default C₃ policy: land on the next arm after the source."""
        return self.collapse(next_arm_c3(self.source_arm))

    def as_dict(self) -> dict:
        return {
            "kind": "BranchingResult",
            "magnitude": self.magnitude,
            "candidates": list(self.candidates),
            "source_arm": self.source_arm,
            "policy": self.policy,
            "dest": self.dest,
        }


RoutingPolicy = Callable[["PleccativeNumber", float, Arm], Union["PleccativeNumber", BranchingResult]]


def cyclic_c3_policy(pn: "PleccativeNumber", overshoot: float, from_arm: Arm) -> "PleccativeNumber":
    """Pluggable policy: route exploratory overshoot via C₃ rotation."""
    return PleccativeNumber(next_arm_c3(from_arm), abs(overshoot), dest="?")


def superposition_policy(
    pn: "PleccativeNumber", overshoot: float, from_arm: Arm
) -> BranchingResult:
    """Default exploratory policy: return all three arms as unresolved candidates."""
    return BranchingResult(
        magnitude=abs(overshoot),
        candidates=ARMS,
        source_arm=from_arm,
        policy="superposition",
        dest="?",
    )


# ---------------------------------------------------------------------------
# PleccativeNumber
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PleccativeNumber:
    """3-ray Y-shaped number with intentional destination.

    Parameters
    ----------
    arm :
        Active ray ``'+'`` (belief / positive), ``'-'`` (disbelief / negative),
        or ``'|'`` (uncertainty / neutrality).
    mag :
        Non-negative magnitude along that ray.
    dest :
        Intentional logic destination. ``'?'`` = open / exploratory (does not
        pre-commit the end from the beginning). Bound ``'+'/'-'/'|'`` commits
        the ZeroHub routing target when addition crosses Indicative Zero.
    """

    arm: Arm
    mag: float
    dest: Dest = "?"

    def __post_init__(self) -> None:
        object.__setattr__(self, "arm", _validate_arm(self.arm))
        object.__setattr__(self, "dest", _validate_dest(self.dest))
        mag = float(self.mag)
        if mag < 0:
            raise ValueError(f"mag must be >= 0, got {mag}")
        object.__setattr__(self, "mag", mag)

    # -- constructors -------------------------------------------------------

    @staticmethod
    def zero(dest: Dest = "?") -> "PleccativeNumber":
        """Indicative Zero as a PleccativeNumber sitting on the hub (mag=0)."""
        return PleccativeNumber("+", 0.0, dest=dest)

    @staticmethod
    def from_scalar(x: float, dest: Dest = "?") -> "PleccativeNumber":
        """Lift a signed scalar onto the Y (``|`` unused; zero → hub)."""
        return pleccative_from_signed(x, dest=dest)

    def with_dest(self, dest: Dest) -> "PleccativeNumber":
        return PleccativeNumber(self.arm, self.mag, dest=dest)

    def with_arm(self, arm: Arm) -> "PleccativeNumber":
        return PleccativeNumber(arm, self.mag, dest=self.dest)

    # -- predicates ---------------------------------------------------------

    @property
    def is_zero(self) -> bool:
        return self.mag == 0.0

    @property
    def is_exploratory(self) -> bool:
        return self.dest == "?"

    @property
    def is_bound(self) -> bool:
        return self.dest in BOUND_DESTS

    # -- projections --------------------------------------------------------

    def to_signed_1d(self) -> float:
        """Naive 1D collapse: ``+mag``, ``-mag``, or ``0`` for ``|`` (loses neutrality)."""
        if self.arm == "+":
            return self.mag
        if self.arm == "-":
            return -self.mag
        return 0.0

    def to_simplex_masses(self, W: float = 0.0) -> Tuple[float, float, float]:
        """Map ray masses to unnormalized (b, d, u) evidence; ``|`` → uncertainty."""
        b = self.mag if self.arm == "+" else 0.0
        d = self.mag if self.arm == "-" else 0.0
        u = self.mag if self.arm == "|" else float(W)
        return b, d, u

    def as_dict(self) -> dict:
        return {"arm": self.arm, "mag": self.mag, "dest": self.dest}

    def __repr__(self) -> str:
        return f"PleccativeNumber({self.arm!r}, {self.mag:g}, dest={self.dest!r})"

    # -- arithmetic (delegates to ZeroHub for addition) ---------------------

    def __add__(self, other: object) -> Union["PleccativeNumber", BranchingResult]:
        if not isinstance(other, PleccativeNumber):
            return NotImplemented
        return ZeroHub.add(self, other)

    def __sub__(self, other: object) -> Union["PleccativeNumber", BranchingResult]:
        if not isinstance(other, PleccativeNumber):
            return NotImplemented
        return ZeroHub.add(self, ZeroHub.negate(other))

    def __mul__(self, other: object) -> "PleccativeNumber":
        if isinstance(other, (int, float)):
            return ZeroHub.scale(self, float(other))
        if isinstance(other, PleccativeNumber):
            return ZeroHub.multiply(self, other)
        return NotImplemented

    def __rmul__(self, other: object) -> "PleccativeNumber":
        if isinstance(other, (int, float)):
            return ZeroHub.scale(self, float(other))
        return NotImplemented

    def __truediv__(self, other: object) -> "PleccativeNumber":
        if isinstance(other, (int, float)):
            return ZeroHub.scale(self, 1.0 / float(other))
        if isinstance(other, PleccativeNumber):
            return ZeroHub.divide(self, other)
        return NotImplemented

    def __neg__(self) -> "PleccativeNumber":
        return ZeroHub.negate(self)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PleccativeNumber):
            return NotImplemented
        if self.is_zero and other.is_zero:
            # Zero sits on the hub: arm is irrelevant; dest may still differ.
            return self.dest == other.dest
        return self.arm == other.arm and self.mag == other.mag and self.dest == other.dest


def pleccative_from_signed(x: float, dest: Dest = "?") -> PleccativeNumber:
    """Lift a signed scalar onto the Y (``|`` unused; zero → hub)."""
    if x > 0:
        return PleccativeNumber("+", float(x), dest=dest)
    if x < 0:
        return PleccativeNumber("-", float(-x), dest=dest)
    return PleccativeNumber.zero(dest=dest)


# ---------------------------------------------------------------------------
# ZeroHub — Indicative Zero
# ---------------------------------------------------------------------------


@dataclass
class ZeroHub:
    """Indicative Zero: 3-way routing hub for Pleccative addition.

    When same-arm magnitudes cancel past zero, the hub inspects intentional
    ``dest`` instead of annihilating into a scalar.
    """

    exploratory_policy: RoutingPolicy = field(default=superposition_policy)
    traces: List[RouteTrace] = field(default_factory=list, repr=False)

    @staticmethod
    def negate(pn: PleccativeNumber) -> PleccativeNumber:
        """Negation flips arm via opposition; ``|`` stays ``|``; ``dest`` preserved."""
        if pn.is_zero:
            return PleccativeNumber.zero(dest=pn.dest)
        return PleccativeNumber(opposite_arm(pn.arm), pn.mag, dest=pn.dest)

    @staticmethod
    def scale(pn: PleccativeNumber, k: float) -> PleccativeNumber:
        """Scalar multiply. Negative ``k`` flips arm; ``dest`` preserved."""
        if k == 0.0 or pn.is_zero:
            return PleccativeNumber.zero(dest=pn.dest)
        if k > 0:
            return PleccativeNumber(pn.arm, pn.mag * k, dest=pn.dest)
        return PleccativeNumber(opposite_arm(pn.arm), pn.mag * abs(k), dest=pn.dest)

    @staticmethod
    def _combine_dest(a: Dest, b: Dest) -> Dest:
        """Dest propagation: bound beats ``?``; conflicting bounds → ``?``."""
        if a == "?":
            return b
        if b == "?":
            return a
        if a == b:
            return a
        return "?"

    @classmethod
    def multiply(cls, a: PleccativeNumber, b: PleccativeNumber) -> PleccativeNumber:
        """Ray product.

        Rules
        -----
        - Magnitude multiplies.
        - Arm: same arms → ``+`` (square); opposite ``+/-`` → ``-``;
          any factor involving ``|`` → ``|`` (neutrality absorbs).
        - ``dest`` combined via :meth:`_combine_dest`.
        """
        dest = cls._combine_dest(a.dest, b.dest)
        mag = a.mag * b.mag
        if mag == 0.0:
            return PleccativeNumber.zero(dest=dest)
        if a.arm == "|" or b.arm == "|":
            arm: Arm = "|"
        elif a.arm == b.arm:
            arm = "+"
        else:
            # {+, -} pair
            arm = "-"
        return PleccativeNumber(arm, mag, dest=dest)

    @classmethod
    def divide(cls, a: PleccativeNumber, b: PleccativeNumber) -> PleccativeNumber:
        if b.is_zero:
            raise ZeroDivisionError("Pleccative division by Indicative Zero")
        inv = PleccativeNumber(b.arm, 1.0 / b.mag, dest=b.dest)
        return cls.multiply(a, inv)

    def route_overshoot(
        self,
        from_arm: Arm,
        overshoot: float,
        dest: Dest,
        left: PleccativeNumber,
        right: PleccativeNumber,
    ) -> Union[PleccativeNumber, BranchingResult]:
        """Route a positive overshoot after canceling through the hub."""
        overshoot = abs(float(overshoot))
        if overshoot == 0.0:
            return PleccativeNumber.zero(dest=dest)

        if dest in BOUND_DESTS:
            result: Union[PleccativeNumber, BranchingResult] = PleccativeNumber(
                dest, overshoot, dest=dest  # type: ignore[arg-type]
            )
            note = f"bound dest={dest!r} → route overshoot onto arm {dest!r}"
        else:
            # Exploratory: do not silently collapse
            result = self.exploratory_policy(
                PleccativeNumber(from_arm, 0.0, dest="?"), overshoot, from_arm
            )
            note = "dest='?' → exploratory branching (no silent collapse)"

        self.traces.append(
            RouteTrace(
                op="add/cross-zero",
                left=left,
                right=right,
                crossed_zero=True,
                dest_used=dest,
                overshoot=overshoot,
                result=result,
                note=note,
            )
        )
        return result

    @classmethod
    def add(
        cls,
        a: PleccativeNumber,
        b: PleccativeNumber,
        hub: Optional["ZeroHub"] = None,
    ) -> Union[PleccativeNumber, BranchingResult]:
        """Pleccative addition with Indicative Zero routing.

        Cases
        -----
        1. Either is zero → return the other (dest combined).
        2. Same arm → magnitudes add; dest combined.
        3. Different arms → cancel on the smaller; if exact cancel → hub zero;
           if overshoot → :meth:`route_overshoot` using the **surviving**
           operand's dest (intentional logic of the direction that wins), or
           the combined dest if both bound.
        """
        hub = hub or _DEFAULT_HUB
        dest = cls._combine_dest(a.dest, b.dest)

        if a.is_zero:
            return PleccativeNumber(b.arm, b.mag, dest=dest) if not b.is_zero else PleccativeNumber.zero(dest=dest)
        if b.is_zero:
            return PleccativeNumber(a.arm, a.mag, dest=dest)

        if a.arm == b.arm:
            return PleccativeNumber(a.arm, a.mag + b.mag, dest=dest)

        # Different arms: cancel
        if a.mag == b.mag:
            hub.traces.append(
                RouteTrace(
                    op="add/exact-cancel",
                    left=a,
                    right=b,
                    crossed_zero=True,
                    dest_used=dest,
                    overshoot=0.0,
                    result=PleccativeNumber.zero(dest=dest),
                    note="exact cancel → Indicative Zero hub",
                )
            )
            return PleccativeNumber.zero(dest=dest)

        if a.mag > b.mag:
            survivor, consumed = a, b
        else:
            survivor, consumed = b, a
        overshoot = survivor.mag - consumed.mag

        # Intentional routing: prefer the survivor's bound dest if set,
        # else combined dest, else exploratory.
        route_dest: Dest = survivor.dest if survivor.is_bound else dest
        return hub.route_overshoot(
            from_arm=survivor.arm,
            overshoot=overshoot,
            dest=route_dest,
            left=a,
            right=b,
        )

    def clear_traces(self) -> None:
        self.traces.clear()

    def last_trace(self) -> Optional[RouteTrace]:
        return self.traces[-1] if self.traces else None


_DEFAULT_HUB = ZeroHub()


# ---------------------------------------------------------------------------
# Naive 1D Y-ray arithmetic (for axiom counterexamples)
# ---------------------------------------------------------------------------


# Unit vectors at 120° for the naive Y (before single-ray snap)
_Y_VEC = {
    "+": (1.0, 0.0),
    "-": (-0.5, float(np.sqrt(3) / 2)),
    "|": (-0.5, float(-np.sqrt(3) / 2)),
}


@dataclass(frozen=True)
class NaiveYRay:
    """Naive 3-ray Y arithmetic: vector-add in the plane, then snap to one ray.

    This is the broken baseline the Indicative Zero improves upon. Snapping
    after each binary op destroys associativity (and can break other laws),
    and collapsing ``|→0`` on the signed line erases the third epistemic axis.
    """

    arm: Arm
    mag: float

    def to_1d(self) -> float:
        """Signed-line collapse: ``|`` → 0 (neutrality annihilated)."""
        if self.arm == "+":
            return self.mag
        if self.arm == "-":
            return -self.mag
        return 0.0

    def to_vec(self) -> Tuple[float, float]:
        vx, vy = _Y_VEC[self.arm]
        return (self.mag * vx, self.mag * vy)

    @staticmethod
    def from_vec(x: float, y: float) -> "NaiveYRay":
        """Snap a plane vector onto the nearest of the three Y-rays."""
        if abs(x) < 1e-15 and abs(y) < 1e-15:
            return NaiveYRay("+", 0.0)
        best_arm: Arm = "+"
        best_dot = -1e300
        for arm, (vx, vy) in _Y_VEC.items():
            dot = x * vx + y * vy
            if dot > best_dot:
                best_dot = dot
                best_arm = arm  # type: ignore[assignment]
        # Projected magnitude along that unit ray
        vx, vy = _Y_VEC[best_arm]
        mag = max(0.0, x * vx + y * vy)
        return NaiveYRay(best_arm, mag)

    def __add__(self, other: "NaiveYRay") -> "NaiveYRay":
        x1, y1 = self.to_vec()
        x2, y2 = other.to_vec()
        return NaiveYRay.from_vec(x1 + x2, y1 + y2)

    def __mul__(self, other: object) -> "NaiveYRay":
        if isinstance(other, (int, float)):
            k = float(other)
            if k >= 0:
                return NaiveYRay(self.arm, self.mag * k)
            return NaiveYRay(opposite_arm(self.arm), self.mag * abs(k))
        if isinstance(other, NaiveYRay):
            # Naive: multiply 1D projections then lift (destroys | structure)
            s = self.to_1d() * other.to_1d()
            if s > 0:
                return NaiveYRay("+", s)
            if s < 0:
                return NaiveYRay("-", -s)
            return NaiveYRay("+", 0.0)
        return NotImplemented

    def __rmul__(self, other: object) -> "NaiveYRay":
        if isinstance(other, (int, float)):
            return self.__mul__(other)
        return NotImplemented


# ---------------------------------------------------------------------------
# TriadicPhasor — μ₃ / Eisenstein
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TriadicPhasor:
    """Exact 3-way symmetric number ``a + bω + cω²`` (Eisenstein / μ₃ lift).

    With ``ω = e^{i 2π/3}`` and the cyclotomic identity ``1 + ω + ω² = 0``.
    Coefficients ``(a, b, c)`` are real. The representation is unique up to
    adding ``(t, t, t)`` (kernel of the map to ℂ); we keep the raw triple and
    expose :meth:`normalized` which subtracts the mean.
    """

    a: float
    b: float
    c: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "a", float(self.a))
        object.__setattr__(self, "b", float(self.b))
        object.__setattr__(self, "c", float(self.c))

    @staticmethod
    def zero() -> "TriadicPhasor":
        return TriadicPhasor(0.0, 0.0, 0.0)

    @staticmethod
    def one() -> "TriadicPhasor":
        return TriadicPhasor(1.0, 0.0, 0.0)

    @staticmethod
    def omega() -> "TriadicPhasor":
        return TriadicPhasor(0.0, 1.0, 0.0)

    @staticmethod
    def omega2() -> "TriadicPhasor":
        return TriadicPhasor(0.0, 0.0, 1.0)

    @staticmethod
    def from_arm(arm: Arm, mag: float = 1.0) -> "TriadicPhasor":
        """Embed a Y-ray into μ₃: ``+→1``, ``|→ω``, ``-→ω²``."""
        mag = float(mag)
        if arm == "+":
            return TriadicPhasor(mag, 0.0, 0.0)
        if arm == "|":
            return TriadicPhasor(0.0, mag, 0.0)
        return TriadicPhasor(0.0, 0.0, mag)

    def normalized(self) -> "TriadicPhasor":
        """Subtract mean so ``a+b+c = 0`` (canonical section of the ℂ projection)."""
        m = (self.a + self.b + self.c) / 3.0
        return TriadicPhasor(self.a - m, self.b - m, self.c - m)

    def coeffs(self) -> Tuple[float, float, float]:
        return (self.a, self.b, self.c)

    def __add__(self, other: object) -> "TriadicPhasor":
        if not isinstance(other, TriadicPhasor):
            return NotImplemented
        return TriadicPhasor(self.a + other.a, self.b + other.b, self.c + other.c)

    def __sub__(self, other: object) -> "TriadicPhasor":
        if not isinstance(other, TriadicPhasor):
            return NotImplemented
        return TriadicPhasor(self.a - other.a, self.b - other.b, self.c - other.c)

    def __neg__(self) -> "TriadicPhasor":
        return TriadicPhasor(-self.a, -self.b, -self.c)

    def __mul__(self, other: object) -> "TriadicPhasor":
        if isinstance(other, (int, float)):
            k = float(other)
            return TriadicPhasor(self.a * k, self.b * k, self.c * k)
        if not isinstance(other, TriadicPhasor):
            return NotImplemented
        # (a + bω + cω²)(a' + b'ω + c'ω²) using ω²·ω² = ω⁴ = ω, ω·ω² = ω³ = 1
        a, b, c = self.a, self.b, self.c
        ap, bp, cp = other.a, other.b, other.c
        # 1-coeff: a*a' + b*c'*(ω·ω²=1) + c*b'*(ω²·ω=1)
        # ω-coeff: a*b' + b*a' + c*c'*(ω²·ω²=ω⁴=ω)
        # ω²-coeff: a*c' + c*a' + b*b'*(ω·ω=ω²)
        return TriadicPhasor(
            a * ap + b * cp + c * bp,
            a * bp + b * ap + c * cp,
            a * cp + c * ap + b * bp,
        )

    def __rmul__(self, other: object) -> "TriadicPhasor":
        if isinstance(other, (int, float)):
            return self.__mul__(other)
        return NotImplemented

    def rotate_c3(self) -> "TriadicPhasor":
        """Multiply by ω: ``(a,b,c) → (c, a, b)`` in the 1,ω,ω² basis after using ``ω³=1``.

        ``ω(a + bω + cω²) = aω + bω² + cω³ = c + aω + bω²``.
        """
        return TriadicPhasor(self.c, self.a, self.b)

    def to_complex(self) -> complex:
        """Project to ℂ via ``a + bω + cω²``."""
        return complex(self.a + self.b * OMEGA + self.c * OMEGA2)

    def to_real(self) -> float:
        """Project to ℝ as the real part of the ℂ embedding."""
        return float(np.real(self.to_complex()))

    def almost_equal(self, other: "TriadicPhasor", atol: float = 1e-9) -> bool:
        return (
            abs(self.a - other.a) <= atol
            and abs(self.b - other.b) <= atol
            and abs(self.c - other.c) <= atol
        )

    @staticmethod
    def cyclotomic_sum() -> "TriadicPhasor":
        """``1 + ω + ω²`` as a TriadicPhasor (equals the zero element in ℂ)."""
        return TriadicPhasor.one() + TriadicPhasor.omega() + TriadicPhasor.omega2()


def pleccative_to_phasor(pn: PleccativeNumber) -> TriadicPhasor:
    return TriadicPhasor.from_arm(pn.arm, pn.mag)


def phasor_dominant_arm(tp: TriadicPhasor) -> Arm:
    """Read out the dominant μ₃ coefficient as a Y-arm."""
    coeffs = {"+": tp.a, "|": tp.b, "-": tp.c}
    return max(coeffs, key=coeffs.get)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Evidential simplex helpers used by the axiom suite
# ---------------------------------------------------------------------------


def simplex_readout_pi(b: float, d: float, u: float) -> float:
    """Readout ``π(b,d,u) = b - d`` (signed belief; neutrality ``u`` orthogonal)."""
    return float(b) - float(d)


def simplex_from_masses(b: float, d: float, u: float) -> Tuple[float, float, float]:
    total = b + d + u
    if total <= 0:
        return (0.0, 0.0, 1.0)
    return (b / total, d / total, u / total)
