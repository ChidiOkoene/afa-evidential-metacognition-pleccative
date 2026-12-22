#!/usr/bin/env python3
"""Reproduce benchmark v2: structured Hamming-reward F₂⁴ with flip modes."""

from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from afa_metacog.baselines import (
    DiscountedTSAgent,
    EpsGreedyAgent,
    SlidingWindowUCB,
    tune_discounted_ts_gamma,
)
from afa_metacog.environments import (
    DIST_PROBS_V2,
    hamming,
    make_hamming_schedule,
    precompute_reward_table,
)
from afa_metacog.explorer import FlatEvidentialExplorer
from afa_metacog.metrics import collect_recoveries, format_table, save_csv, save_json, summarize_agent
from benchmarks._paths import RESULTS_DIR

N_RULES = 16
T_STEPS = 600
FLIP_INTERVAL = 120
N_SEEDS = 80


def _tune_gamma(mode: str) -> float:
    def episode(gamma: float, seed: int) -> float:
        env_rng = np.random.default_rng(2000 + seed)
        regimes = make_hamming_schedule(env_rng, N_RULES, T_STEPS, FLIP_INTERVAL, mode=mode)
        ag = DiscountedTSAgent(N_RULES, gamma=gamma)
        ag_rng = np.random.default_rng(6000 + seed)
        c = 0
        for t in range(T_STEPS):
            reg = regimes[t // FLIP_INTERVAL]
            a = ag.select(ag_rng)
            r = 1.0 if env_rng.random() < reg.probs[a] else -1.0
            ag.update(a, r)
            if a == reg.good:
                c += 1
        return c / T_STEPS

    return tune_discounted_ts_gamma(episode, n_tune_seeds=25)


def evaluate_mode(mode: str, n_seeds: int = N_SEEDS) -> Tuple[List[Tuple[str, Callable]], Dict[str, np.ndarray], List[Dict]]:
    best_gamma = _tune_gamma(mode)
    agents_spec = [
        ("1D ε-Greedy", lambda: EpsGreedyAgent(N_RULES, eps=0.10, alpha=0.25)),
        ("Sliding-Window UCB (W=50)", lambda: SlidingWindowUCB(N_RULES, window=50, c=1.0)),
        (f"Tuned Discounted TS (γ={best_gamma})", lambda: DiscountedTSAgent(N_RULES, gamma=best_gamma)),
        (
            "Evidential+K + Rand Perm",
            lambda: FlatEvidentialExplorer(4, explorer="rand_perm", gate="ema", conflict_thresh=0.52),
        ),
        (
            "Evidential+K + Afa F2^4 XOR",
            lambda: FlatEvidentialExplorer(4, explorer="afa_xor", gate="ema", conflict_thresh=0.52),
        ),
    ]

    acc_curves = {name: np.zeros((n_seeds, T_STEPS)) for name, _ in agents_spec}
    persev_err = {name: [] for name, _ in agents_spec}
    rec_times = {name: [] for name, _ in agents_spec}
    ambig_picks = {name: [] for name, _ in agents_spec}

    for seed in range(n_seeds):
        env_rng = np.random.default_rng(3000 + seed)
        regimes = make_hamming_schedule(env_rng, N_RULES, T_STEPS, FLIP_INTERVAL, mode=mode)
        reward_table = precompute_reward_table(env_rng, regimes, T_STEPS, FLIP_INTERVAL)

        for name, ctor in agents_spec:
            ag = ctor()
            ag_rng = np.random.default_rng(7000 + seed)
            seq = np.zeros(T_STEPS)
            persev = 0
            ambig_c = 0
            for t in range(T_STEPS):
                reg_idx = t // FLIP_INTERVAL
                good = regimes[reg_idx].good
                ambig = regimes[reg_idx].ambig
                prev_good = regimes[reg_idx - 1].good if reg_idx > 0 else -1
                a = ag.select(ag_rng)
                r = reward_table[t, a]
                if isinstance(ag, FlatEvidentialExplorer):
                    ag.update(a, r, ag_rng)
                else:
                    ag.update(a, r)
                if a == good:
                    seq[t] = 1.0
                if reg_idx > 0 and (t % FLIP_INTERVAL) < 40 and a == prev_good:
                    persev += 1
                if a in ambig:
                    ambig_c += 1
            acc_curves[name][seed] = seq
            persev_err[name].append(persev)
            ambig_picks[name].append(ambig_c)
            rec_times[name].extend(collect_recoveries(seq, T_STEPS, FLIP_INTERVAL))

    rows = [
        summarize_agent(
            name,
            acc_curves[name],
            rec_times[name],
            persev_err[name],
            ambig_picks[name],
        )
        for name, _ in agents_spec
    ]
    for row in rows:
        row["mode"] = mode
        row["best_ts_gamma"] = best_gamma

    print(f"\n=== MODE: {mode.upper()} FLIPS ({n_seeds} seeds, best TS γ={best_gamma}) ===")
    print(
        format_table(
            rows,
            [
                ("agent", "Agent", "s"),
                ("opt_acc_pct", "Opt Acc %", ".2f"),
                ("post_flip_recovery", "Post-Flip Rec", ".1f"),
                ("persev_errors", "Persev Err", ".1f"),
                ("ambig_picks", "Ambig Picks", ".1f"),
            ],
        )
    )
    return agents_spec, acc_curves, rows


def check_stationary_false_alarms(n_seeds: int = 50) -> Dict:
    triggers = []
    accs = []
    for seed in range(n_seeds):
        env_rng = np.random.default_rng(9000 + seed)
        good = int(env_rng.integers(N_RULES))
        probs = np.array([DIST_PROBS_V2[hamming(x, good)] for x in range(N_RULES)], dtype=float)
        ag = FlatEvidentialExplorer(4, explorer="afa_xor", gate="ema", conflict_thresh=0.52)
        ag_rng = np.random.default_rng(9500 + seed)
        c = 0
        for t in range(300):
            a = ag.select(ag_rng)
            r = 1.0 if env_rng.random() < probs[a] else -1.0
            ag.update(a, r, ag_rng)
            if a == good:
                c += 1
        triggers.append(ag.triggers)
        accs.append(c / 300.0)
    summary = {
        "mean_false_alarms": float(np.mean(triggers)),
        "stationary_opt_acc_pct": float(100.0 * np.mean(accs)),
        "n_seeds": n_seeds,
        "steps": 300,
    }
    print("\n=== STATIONARY NOISE CHECK (0 flips, 300 steps) ===")
    print(
        f"Mean false-alarm triggers per 300 steps: {summary['mean_false_alarms']:.2f} | "
        f"Stationary Optimal Acc: {summary['stationary_opt_acc_pct']:.2f}%"
    )
    return summary


def run_v2(n_seeds: int = N_SEEDS) -> Dict:
    spec_s, curves_s, rows_s = evaluate_mode("structured", n_seeds=n_seeds)
    spec_u, curves_u, rows_u = evaluate_mode("uniform", n_seeds=n_seeds)
    stationary = check_stationary_false_alarms()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(
        RESULTS_DIR / "v2_summary.json",
        {
            "benchmark": "v2",
            "n_seeds": n_seeds,
            "structured": rows_s,
            "uniform": rows_u,
            "stationary_false_alarms": stationary,
        },
    )
    save_csv(
        RESULTS_DIR / "v2_summary.csv",
        rows_s + rows_u,
        [
            "mode",
            "agent",
            "opt_acc_pct",
            "opt_acc_pct_se",
            "post_flip_recovery",
            "post_flip_recovery_se",
            "persev_errors",
            "ambig_picks",
            "best_ts_gamma",
        ],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)
    palette = ["#94a3b8", "#f59e0b", "#3b82f6", "#a855f7", "#10b981"]
    kernel = np.ones(15) / 15.0
    for ax, title, spec, curves in [
        (ax1, "Structured / Opposition Flips (Hamming ≥ 3)", spec_s, curves_s),
        (ax2, "Arbitrary Uniform Rule Flips", spec_u, curves_u),
    ]:
        for (name, _), col in zip(spec, palette):
            smooth = np.convolve(np.mean(curves[name], axis=0), kernel, mode="same")
            lw = 2.6 if "Afa" in name else 1.8
            ax.plot(smooth * 100, label=name, color=col, linewidth=lw)
        for flip in range(FLIP_INTERVAL, T_STEPS, FLIP_INTERVAL):
            ax.axvline(flip, color="#ef4444", linestyle="--", alpha=0.45, linewidth=1.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylabel("Optimal Rule Rate (%)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.2)
    plt.tight_layout()
    fig_path = RESULTS_DIR / "v2_results.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved v2 plot to {fig_path}")
    return {"structured": rows_s, "uniform": rows_u, "stationary": stationary, "figure": str(fig_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    args = parser.parse_args()
    run_v2(n_seeds=args.seeds)


if __name__ == "__main__":
    main()
