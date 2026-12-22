#!/usr/bin/env python3
"""3-way cyclic regime: μ₃ / Indicative-Zero vs (b,d,u)+C₃ vs 1D baselines.

Environment has exact C₃ (120°) symmetry: optimal phase advances 0→1→2→0.
The μ₃ / Indicative-Zero router rotates belief by ω on conflict; the evidential
simplex agent explores in C₃ order (Afa cyclic algebra specialized to |A|=3).
"""

from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from afa_metacog.baselines import DiscountedTSAgent, EpsGreedyAgent, UCB1Agent
from afa_metacog.cusum import EMAConflictGate
from afa_metacog.environments import make_cyclic_c3_schedule, precompute_reward_table
from afa_metacog.evidential import dempster_conflict, opinions_from_counts, project_1d
from afa_metacog.metrics import collect_recoveries, format_table, save_csv, save_json, summarize_agent
from afa_metacog.pleccative import (
    PleccativeNumber,
    TriadicPhasor,
    ZeroHub,
    cyclic_c3_policy,
)
from benchmarks._paths import RESULTS_DIR

N_ARMS = 3
T_STEPS = 600
FLIP_INTERVAL = 100
N_SEEDS = 80

# Map arm index ↔ Y-ray / μ₃ coefficient
ARM_TO_RAY = {0: "+", 1: "|", 2: "-"}
RAY_TO_ARM = {"+": 0, "|": 1, "-": 2}


class EvidentialC3Explorer:
    """(b,d,u) simplex agent with conflict-gated C₃ cyclic exploration.

    On |A|=3 the Afa F₂ⁿ XOR sweep specializes to the cyclic group C₃: after a
    conflict trigger, probe ``best→best+1→best+2`` (mod 3).
    """

    def __init__(
        self,
        gamma: float = 0.97,
        W: float = 2.0,
        conflict_thresh: float = 0.52,
        confidence_min: float = 0.55,
    ) -> None:
        self.gamma = float(gamma)
        self.W = float(W)
        self.pos = np.zeros(N_ARMS)
        self.neg = np.zeros(N_ARMS)
        self.queue: List[int] = []
        self.triggers = 0
        self.gate = EMAConflictGate(thresh=conflict_thresh, confidence_min=confidence_min)

    def select(self, rng: np.random.Generator) -> int:
        if self.queue:
            return int(self.queue.pop(0))
        b, d, u = opinions_from_counts(self.pos, self.neg, W=self.W)
        proj = project_1d(b, d, u)
        return int(np.argmax(proj))

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        b_old, d_old, u_old = opinions_from_counts(self.pos[a], self.neg[a], W=self.W)
        K = float(dempster_conflict(float(b_old), float(d_old), float(r)))
        conf = 1.0 - float(u_old)
        fired = self.gate.observe(K, belief=conf)

        self.pos *= self.gamma
        self.neg *= self.gamma
        if r > 0:
            self.pos[a] += 1.0
        else:
            self.neg[a] += 1.0

        if fired:
            self.triggers += 1
            best = int(np.argmax(project_1d(*opinions_from_counts(self.pos, self.neg, W=self.W))))
            # C₃ cyclic probe queue (Afa cyclic algebra on three rays)
            self.queue = [(best + 1) % 3, (best + 2) % 3, best]


class Mu3IndicativeRouter:
    """μ₃ / Eisenstein phasor head with Indicative-Zero intentional routing.

    Evidence lives as a ``TriadicPhasor`` ``a + bω + cω²`` (one coefficient per
    120° arm). On Dempster conflict the hub **rotates by ω** — transferring
    learned mass onto the next C₃ phase — and binds intentional ``dest`` to that
    phase instead of annihilating through a scalar zero. Negative evidence is
    routed through ``ZeroHub`` with cyclic exploratory policy when ``dest='?'``.
    """

    def __init__(
        self,
        gamma: float = 0.97,
        W: float = 2.0,
        conflict_thresh: float = 0.52,
        confidence_min: float = 0.55,
    ) -> None:
        self.gamma = float(gamma)
        self.W = float(W)
        self.pos = np.zeros(N_ARMS)
        self.neg = np.zeros(N_ARMS)
        self.hub = ZeroHub(exploratory_policy=cyclic_c3_policy)
        self.dest: str = "?"
        self.queue: List[int] = []
        self.triggers = 0
        self.gate = EMAConflictGate(thresh=conflict_thresh, confidence_min=confidence_min)

    def phasor(self) -> TriadicPhasor:
        """Current μ₃ belief from net evidence (pos − neg), floored at 0."""
        net = np.maximum(self.pos - self.neg, 0.0)
        return TriadicPhasor(float(net[0]), float(net[1]), float(net[2]))

    def select(self, rng: np.random.Generator) -> int:
        if self.queue:
            return int(self.queue.pop(0))
        b, d, u = opinions_from_counts(self.pos, self.neg, W=self.W)
        proj = np.asarray(project_1d(b, d, u), dtype=float)
        m = np.max(proj)
        return int(rng.choice(np.flatnonzero(np.isclose(proj, m))))

    def update(self, a: int, r: float, rng: Optional[np.random.Generator] = None) -> None:
        b_old, d_old, u_old = opinions_from_counts(self.pos[a], self.neg[a], W=self.W)
        K = float(dempster_conflict(float(b_old), float(d_old), float(r)))
        conf = 1.0 - float(u_old)
        fired = self.gate.observe(K, belief=conf)

        ray = ARM_TO_RAY[a]
        self.pos *= self.gamma
        self.neg *= self.gamma

        if r > 0:
            self.pos[a] += 1.0
            # Bound intention to the reinforced arm
            self.dest = ray
        else:
            # Indicative-Zero routing of a unit cancellation on this ray
            before = PleccativeNumber(ray, max(float(self.pos[a] - self.neg[a]), 0.0), dest=self.dest)  # type: ignore[arg-type]
            opp = {"+": "-", "-": "+", "|": "|"}[ray]
            punch = PleccativeNumber(opp, 1.0, dest=self.dest)  # type: ignore[arg-type]
            routed = ZeroHub.add(before, punch, hub=self.hub)
            self.neg[a] += 1.0
            if hasattr(routed, "arm") and routed.mag > 0:
                # Overshoot landed on dest / C₃ next — seed that arm
                landed = RAY_TO_ARM[routed.arm]
                if landed != a:
                    self.pos[landed] += 0.25 * float(routed.mag)
                self.dest = routed.arm

        if fired:
            self.triggers += 1
            # Exact C₃ rotation: multiply belief by ω (roll evidence forward)
            self.pos = np.roll(self.pos, 1)
            self.neg = np.roll(self.neg, 1)
            rotated = self.phasor()  # post-roll μ₃ state
            new_best = int(np.argmax([rotated.a, rotated.b, rotated.c]))
            # Prefer projection if available
            b, d, u = opinions_from_counts(self.pos, self.neg, W=self.W)
            new_best = int(np.argmax(project_1d(b, d, u)))
            self.dest = ARM_TO_RAY[new_best]
            # Short verify queue — mass already transferred, unlike full re-explore
            self.queue = [new_best, (new_best + 1) % 3]


def build_agents() -> List[Tuple[str, Callable]]:
    return [
        ("1D ε-Greedy", lambda: EpsGreedyAgent(N_ARMS, eps=0.1, alpha=0.25)),
        ("1D UCB1", lambda: UCB1Agent(N_ARMS, c=1.0)),
        ("Discounted TS", lambda: DiscountedTSAgent(N_ARMS, gamma=0.97)),
        ("Evidential (b,d,u) + C₃ Afa", lambda: EvidentialC3Explorer()),
        ("μ₃ + Indicative-Zero router", lambda: Mu3IndicativeRouter()),
    ]


def run_pleccative_cyclic(n_seeds: int = N_SEEDS) -> Dict:
    agents_spec = build_agents()
    acc_curves = {name: np.zeros((n_seeds, T_STEPS)) for name, _ in agents_spec}
    persev_errors = {name: [] for name, _ in agents_spec}
    ambig_picks = {name: [] for name, _ in agents_spec}
    recovery_times = {name: [] for name, _ in agents_spec}
    trigger_counts = {name: [] for name, _ in agents_spec}

    for seed in range(n_seeds):
        env_rng = np.random.default_rng(2000 + seed)
        # Deterministic C₃ schedule; seed only affects reward noise
        regimes = make_cyclic_c3_schedule(
            t_steps=T_STEPS,
            flip_interval=FLIP_INTERVAL,
            start_phase=int(env_rng.integers(3)),
        )
        reward_table = precompute_reward_table(env_rng, regimes, T_STEPS, FLIP_INTERVAL)

        for name, ctor in agents_spec:
            agent = ctor()
            ag_rng = np.random.default_rng(7000 + seed)
            persev = 0
            ambig_cnt = 0
            correct_seq = np.zeros(T_STEPS)

            for t in range(T_STEPS):
                reg_idx = t // FLIP_INTERVAL
                good = regimes[reg_idx].good
                ambig = regimes[reg_idx].ambig
                prev_good = regimes[reg_idx - 1].good if reg_idx > 0 else -1

                a = agent.select(ag_rng)
                r = reward_table[t, a]
                if isinstance(agent, (EvidentialC3Explorer, Mu3IndicativeRouter)):
                    agent.update(a, r, ag_rng)
                else:
                    agent.update(a, r)

                if a == good:
                    correct_seq[t] = 1.0
                if reg_idx > 0 and (t % FLIP_INTERVAL) < 30 and a == prev_good:
                    persev += 1
                if a in ambig:
                    ambig_cnt += 1

            acc_curves[name][seed] = correct_seq
            persev_errors[name].append(persev)
            ambig_picks[name].append(ambig_cnt)
            recovery_times[name].extend(
                collect_recoveries(correct_seq, T_STEPS, FLIP_INTERVAL)
            )
            triggers = getattr(agent, "triggers", 0)
            trigger_counts[name].append(float(triggers))

    rows = []
    for name, _ in agents_spec:
        row = summarize_agent(
            name,
            acc_curves[name],
            recovery_times[name],
            persev_errors[name],
            ambig_picks[name],
        )
        row["mean_triggers"] = float(np.mean(trigger_counts[name]))
        rows.append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(
        RESULTS_DIR / "pleccative_cyclic_summary.json",
        {
            "benchmark": "pleccative_cyclic",
            "n_seeds": n_seeds,
            "t_steps": T_STEPS,
            "flip_interval": FLIP_INTERVAL,
            "n_arms": N_ARMS,
            "symmetry": "C3_120deg",
            "agents": rows,
        },
    )
    save_csv(
        RESULTS_DIR / "pleccative_cyclic_summary.csv",
        rows,
        [
            "agent",
            "opt_acc_pct",
            "opt_acc_pct_se",
            "post_flip_recovery",
            "post_flip_recovery_se",
            "persev_errors",
            "ambig_picks",
            "mean_triggers",
        ],
    )

    # Plot accuracy curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {
        "1D ε-Greedy": "#4C78A8",
        "1D UCB1": "#F58518",
        "Discounted TS": "#E45756",
        "Evidential (b,d,u) + C₃ Afa": "#54A24B",
        "μ₃ + Indicative-Zero router": "#B279A2",
    }
    ax = axes[0]
    for name, _ in agents_spec:
        mean = acc_curves[name].mean(axis=0)
        se = acc_curves[name].std(axis=0) / np.sqrt(n_seeds)
        # Smooth for display
        kernel = np.ones(15) / 15.0
        mean_s = np.convolve(mean, kernel, mode="same")
        ax.plot(mean_s, label=name, color=colors.get(name), linewidth=1.8)
        ax.fill_between(
            np.arange(T_STEPS),
            mean_s - se,
            mean_s + se,
            color=colors.get(name),
            alpha=0.12,
        )
    for flip in range(FLIP_INTERVAL, T_STEPS, FLIP_INTERVAL):
        ax.axvline(flip, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Step")
    ax.set_ylabel("P(optimal)")
    ax.set_title("3-way cyclic C₃ regime (120° phase shifts)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_ylim(0.0, 1.0)

    ax = axes[1]
    names = [r["agent"] for r in rows]
    accs = [r["opt_acc_pct"] for r in rows]
    recs = [r["post_flip_recovery"] for r in rows]
    x = np.arange(len(names))
    ax.bar(x - 0.2, accs, width=0.4, label="Opt Acc %", color="#4C78A8")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, recs, width=0.4, label="Post-flip recovery", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" + ", "\n+ ") for n in names], fontsize=7)
    ax.set_ylabel("Opt Acc %")
    ax2.set_ylabel("Recovery steps")
    ax.set_title("Summary metrics")
    ax.legend(loc="upper left", fontsize=7)
    ax2.legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    fig_path = RESULTS_DIR / "pleccative_cyclic_results.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    print(format_table(
        rows,
        [
            ("agent", "Agent", "s"),
            ("opt_acc_pct", "Opt Acc %", ".2f"),
            ("post_flip_recovery", "Recovery", ".1f"),
            ("persev_errors", "Persev", ".1f"),
        ],
    ))
    print(f"Wrote {fig_path}")
    return {"figure": str(fig_path), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    n = min(args.seeds, 8) if args.quick else args.seeds
    run_pleccative_cyclic(n_seeds=n)


if __name__ == "__main__":
    main()
