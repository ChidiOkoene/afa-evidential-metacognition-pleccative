#!/usr/bin/env python3
"""Reproduce benchmark v1: flat 16-rule non-stationary bandit with silent flips."""

from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from afa_metacog.baselines import DiscountedTSAgent, EpsGreedyAgent, UCB1Agent
from afa_metacog.environments import make_flat_schedule, precompute_reward_table
from afa_metacog.evidential import simplex_to_cartesian
from afa_metacog.explorer import FlatEvidentialExplorer
from afa_metacog.metrics import collect_recoveries, format_table, save_csv, save_json, summarize_agent
from benchmarks._paths import RESULTS_DIR

N_RULES = 16
T_STEPS = 600
FLIP_INTERVAL = 120
N_SEEDS = 80


def build_agents() -> List[Tuple[str, Callable]]:
    return [
        ("1D ε-Greedy", lambda: EpsGreedyAgent(N_RULES, eps=0.1, alpha=0.25)),
        ("1D UCB1", lambda: UCB1Agent(N_RULES, c=1.0)),
        ("Discounted TS (Bayesian)", lambda: DiscountedTSAgent(N_RULES, gamma=0.99)),
        (
            "Evidential+K (Uniform Ablation)",
            lambda: FlatEvidentialExplorer(4, explorer="uniform", gate="ema", conflict_thresh=0.55),
        ),
        (
            "Evidential+K + Afa F2^4 XOR",
            lambda: FlatEvidentialExplorer(4, explorer="afa_xor", gate="ema", conflict_thresh=0.55),
        ),
    ]


def run_v1(n_seeds: int = N_SEEDS) -> Dict:
    agents_spec = build_agents()
    acc_curves = {name: np.zeros((n_seeds, T_STEPS)) for name, _ in agents_spec}
    persev_errors = {name: [] for name, _ in agents_spec}
    ambig_picks = {name: [] for name, _ in agents_spec}
    recovery_times = {name: [] for name, _ in agents_spec}
    sample_traj = None

    for seed in range(n_seeds):
        env_rng = np.random.default_rng(1000 + seed)
        regimes = make_flat_schedule(env_rng, N_RULES, T_STEPS, FLIP_INTERVAL)
        reward_table = precompute_reward_table(env_rng, regimes, T_STEPS, FLIP_INTERVAL)

        for name, ctor in agents_spec:
            agent = ctor()
            ag_rng = np.random.default_rng(5000 + seed)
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
                if isinstance(agent, FlatEvidentialExplorer):
                    agent.update(a, r, ag_rng)
                else:
                    agent.update(a, r)

                if a == good:
                    correct_seq[t] = 1.0
                if reg_idx > 0 and (t % FLIP_INTERVAL) < 40 and a == prev_good:
                    persev += 1
                if a in ambig:
                    ambig_cnt += 1

            acc_curves[name][seed] = correct_seq
            persev_errors[name].append(persev)
            ambig_picks[name].append(ambig_cnt)
            recovery_times[name].extend(collect_recoveries(correct_seq, T_STEPS, FLIP_INTERVAL))

            if seed == 0 and name == "Evidential+K + Afa F2^4 XOR":
                sample_traj = np.array(agent.trajectory)

    rows = [
        summarize_agent(
            name,
            acc_curves[name],
            recovery_times[name],
            persev_errors[name],
            ambig_picks[name],
        )
        for name, _ in agents_spec
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(
        RESULTS_DIR / "v1_summary.json",
        {
            "benchmark": "v1",
            "n_seeds": n_seeds,
            "t_steps": T_STEPS,
            "flip_interval": FLIP_INTERVAL,
            "n_rules": N_RULES,
            "agents": rows,
        },
    )
    save_csv(
        RESULTS_DIR / "v1_summary.csv",
        rows,
        [
            "agent",
            "opt_acc_pct",
            "opt_acc_pct_se",
            "post_flip_recovery",
            "post_flip_recovery_se",
            "persev_errors",
            "ambig_picks",
        ],
    )

    # Plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    colors = {
        "1D ε-Greedy": "#94a3b8",
        "1D UCB1": "#f59e0b",
        "Discounted TS (Bayesian)": "#3b82f6",
        "Evidential+K (Uniform Ablation)": "#a855f7",
        "Evidential+K + Afa F2^4 XOR": "#10b981",
    }
    kernel = np.ones(15) / 15.0
    for name, _ in agents_spec:
        mean_curve = np.mean(acc_curves[name], axis=0)
        smooth = np.convolve(mean_curve, kernel, mode="same")
        lw = 2.6 if "Afa" in name else 1.8
        ax1.plot(smooth * 100, label=name, color=colors[name], linewidth=lw)
    for flip in range(FLIP_INTERVAL, T_STEPS, FLIP_INTERVAL):
        ax1.axvline(flip, color="#ef4444", linestyle="--", alpha=0.5, linewidth=1.1)
    ax1.text(FLIP_INTERVAL + 4, 92, "Silent rule flips", color="#ef4444", fontsize=9)
    ax1.set_title(
        f"Optimal Rule Accuracy Across Silent Regime Flips ({n_seeds} seeds)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Optimal Action Rate (%)")
    ax1.set_ylim(0, 100)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5)

    h = np.sqrt(3) / 2.0
    ax2.plot([0, 1, 0.5, 0], [0, 0, h, 0], "k-", linewidth=1.5)
    ax2.text(-0.06, -0.05, "Disbelief (d=1)\n[-]", fontsize=9, ha="center", fontweight="bold")
    ax2.text(1.06, -0.05, "Belief (b=1)\n[+]", fontsize=9, ha="center", fontweight="bold")
    ax2.text(
        0.5,
        h + 0.04,
        "Uncertainty (u=1)\n[Ignorance / Exploration]",
        fontsize=9,
        ha="center",
        fontweight="bold",
    )
    if sample_traj is not None and len(sample_traj) > 0:
        seg = sample_traj[:240]
        xs, ys = simplex_to_cartesian(seg[:, 0], seg[:, 1], seg[:, 2])
        t_idx = np.arange(len(seg))
        sc = ax2.scatter(xs, ys, c=t_idx, cmap="viridis", s=18, alpha=0.85, zorder=3)
        ax2.plot(xs, ys, color="#64748b", alpha=0.25, linewidth=0.8, zorder=2)
        cbar = plt.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04)
        cbar.set_label("Time Step (flip at t=120)", fontsize=8.5)
    ax2.set_title("Chosen-Action Trajectory on the (b, d, u) Simplex", fontsize=11, fontweight="bold")
    ax2.set_xlim(-0.15, 1.15)
    ax2.set_ylim(-0.12, h + 0.14)
    ax2.axis("off")
    plt.tight_layout()
    fig_path = RESULTS_DIR / "v1_results.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    table = format_table(
        rows,
        [
            ("agent", "Agent", "s"),
            ("opt_acc_pct", "Opt Acc %", ".2f"),
            ("post_flip_recovery", "Post-Flip Rec", ".1f"),
            ("persev_errors", "Persev Err", ".1f"),
            ("ambig_picks", "Ambig Picks", ".1f"),
        ],
    )
    print("=== BENCHMARK v1 SUMMARY ===")
    print(table)
    print(f"Saved plot to {fig_path}")
    return {"rows": rows, "figure": str(fig_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    args = parser.parse_args()
    run_v1(n_seeds=args.seeds)


if __name__ == "__main__":
    main()
