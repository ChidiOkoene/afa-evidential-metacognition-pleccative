#!/usr/bin/env python3
"""Reproduce benchmark v3: bit-factorized F₂ⁿ scaling + calibrated CUSUM phase diagram.

Open problems addressed
-----------------------
1. **Credit assignment**: ``BitFactorizedAfaAgent`` learns a linear digital twin via
   residual RLS on ±1 bit features (not naive ``credit all bits on +1``), then
   refines with an O(n) Hamming-ball-1 local search after structured XOR probes.
2. **CUSUM calibration**: drift ``δ = 2p(1-p) + margin`` tracks the stationary
   expected conflict / failure floor; the ``(p, H)`` sweep reports false-alarm
   rate and post-flip detection delay.
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from afa_metacog.baselines import DiscountedTSAgent, SlidingWindowUCB
from afa_metacog.cusum import CUSUMGate, calibrated_delta, expected_conflict_rate
from afa_metacog.environments import make_scaling_schedule, recovery_time, reward_prob_linear
from afa_metacog.evidential import dempster_conflict
from afa_metacog.explorer import BitFactorizedAfaAgent, FlatEvidentialExplorer
from afa_metacog.metrics import format_table, save_csv, save_json
from benchmarks._paths import RESULTS_DIR


def flip_interval_for(n: int) -> int:
    """Scale regime length so O(n) methods have room while O(2^n) still struggles."""
    return int(max(150, 25 * n))


def run_scaling(
    ns: List[int] | None = None,
    n_seeds: int = 40,
    noise_p: float = 0.12,
) -> Dict:
    if ns is None:
        ns = [4, 6, 8]

    rows = []
    flat_rec_means, bit_rec_means = [], []
    flat_acc_means, bit_acc_means = [], []
    states = []

    print("=== SCALING LAW: bit-factorized residual RLS vs flat O(2^n) ===")
    header = f"{'n (States)':<14} | {'Flat RandPerm Acc':>17} | {'Flat Rec':>10} | {'Bit-Afa Acc':>12} | {'Bit-Afa Rec':>11} | {'DTS Acc':>9} | {'SW-UCB Acc':>11}"
    print(header)
    print("-" * len(header))

    for n in ns:
        flip_interval = flip_interval_for(n)
        t_steps = flip_interval * 4
        states.append(1 << n)

        metrics = {
            "flat": {"acc": [], "rec": []},
            "bit": {"acc": [], "rec": []},
            "dts": {"acc": [], "rec": []},
            "swucb": {"acc": [], "rec": []},
        }

        for seed in range(n_seeds):
            env_rng = np.random.default_rng(1000 * n + seed)
            regimes = make_scaling_schedule(env_rng, n, t_steps, flip_interval)
            reward_table = np.zeros((t_steps, 1 << n))
            for t in range(t_steps):
                good = regimes[t // flip_interval]
                ps = np.array(
                    [reward_prob_linear(a, good, n, noise_p=noise_p) for a in range(1 << n)]
                )
                reward_table[t] = np.where(env_rng.random(1 << n) < ps, 1.0, -1.0)

            agents = {
                "flat": FlatEvidentialExplorer(
                    n, explorer="rand_perm", gate="cusum", cusum_delta=0.25, cusum_H=1.1
                ),
                "bit": BitFactorizedAfaAgent(
                    n,
                    noise_p=noise_p,
                    cusum_H=3.0,
                    local_k=8 if n <= 6 else 10,
                    explore_mult=7.0,
                ),
                "dts": DiscountedTSAgent(1 << n, gamma=0.92),
                "swucb": SlidingWindowUCB(1 << n, window=50),
            }

            for key, ag in agents.items():
                ag_rng = np.random.default_rng(5000 * n + seed + hash(key) % 1000)
                seq = np.zeros(t_steps)
                for t in range(t_steps):
                    good = regimes[t // flip_interval]
                    a = ag.select(ag_rng)
                    r = reward_table[t, a]
                    if key in ("flat", "bit"):
                        ag.update(a, r, ag_rng)
                    else:
                        ag.update(a, r)
                    if a == good:
                        seq[t] = 1.0
                metrics[key]["acc"].append(float(np.mean(seq)))
                for flip_idx in range(1, t_steps // flip_interval):
                    start = flip_idx * flip_interval
                    metrics[key]["rec"].append(
                        recovery_time(seq, start, flip_interval)
                    )

        def pack(key: str) -> Tuple[float, float, float, float]:
            acc = np.asarray(metrics[key]["acc"])
            rec = np.asarray(metrics[key]["rec"])
            return (
                float(100 * np.mean(acc)),
                float(100 * np.std(acc) / np.sqrt(n_seeds)),
                float(np.mean(rec)),
                float(np.std(rec) / np.sqrt(max(1, len(rec)))),
            )

        flat_acc, flat_acc_se, flat_rec, flat_rec_se = pack("flat")
        bit_acc, bit_acc_se, bit_rec, bit_rec_se = pack("bit")
        dts_acc, dts_acc_se, dts_rec, _ = pack("dts")
        sw_acc, sw_acc_se, sw_rec, _ = pack("swucb")

        flat_acc_means.append(flat_acc)
        bit_acc_means.append(bit_acc)
        flat_rec_means.append(flat_rec)
        bit_rec_means.append(bit_rec)

        row = {
            "n": n,
            "states": 1 << n,
            "flip_interval": flip_interval,
            "t_steps": t_steps,
            "n_seeds": n_seeds,
            "noise_p": noise_p,
            "flat_acc_pct": flat_acc,
            "flat_acc_pct_se": flat_acc_se,
            "flat_recovery": flat_rec,
            "flat_recovery_se": flat_rec_se,
            "bit_acc_pct": bit_acc,
            "bit_acc_pct_se": bit_acc_se,
            "bit_recovery": bit_rec,
            "bit_recovery_se": bit_rec_se,
            "dts_acc_pct": dts_acc,
            "dts_acc_pct_se": dts_acc_se,
            "dts_recovery": dts_rec,
            "swucb_acc_pct": sw_acc,
            "swucb_acc_pct_se": sw_acc_se,
            "swucb_recovery": sw_rec,
        }
        rows.append(row)
        print(
            f"n={n} ({1<<n:>3})      | {flat_acc:16.2f}% | {flat_rec:7.1f} st | "
            f"{bit_acc:11.2f}% | {bit_rec:8.1f} st | {dts_acc:8.2f}% | {sw_acc:10.2f}%"
        )

    return {
        "rows": rows,
        "states": states,
        "flat_rec": flat_rec_means,
        "bit_rec": bit_rec_means,
        "flat_acc": flat_acc_means,
        "bit_acc": bit_acc_means,
    }


def run_cusum_phase_diagram(
    ps: List[float] | None = None,
    Hs: List[float] | None = None,
    n_seeds: int = 30,
    steps: int = 300,
    detect_steps: int = 150,
    margin: float = 0.10,
) -> Dict:
    """Sweep stationary false alarms and post-flip detection delay for calibrated CUSUM."""
    if ps is None:
        ps = [0.05, 0.10, 0.15, 0.20, 0.25]
    if Hs is None:
        Hs = [0.6, 0.9, 1.2, 1.5, 1.8, 2.2, 2.8, 3.5, 4.5]

    fa_grid = np.zeros((len(ps), len(Hs)))
    delay_grid = np.zeros((len(ps), len(Hs)))
    detail_rows = []

    print("\n=== CUSUM PHASE DIAGRAM (calibrated δ = 2p(1-p) + margin) ===")
    for ip, p_noise in enumerate(ps):
        delta = calibrated_delta(p_noise, margin=margin)
        for ih, H_val in enumerate(Hs):
            trigs = []
            delays = []
            for seed in range(n_seeds):
                # --- Stationary false alarms on a confident opinion ---
                env_rng = np.random.default_rng(8000 + 100 * ip + seed)
                gate = CUSUMGate(delta=delta, H=H_val, confidence_min=0.55)
                belief, disbelief = 0.85, 0.10
                for t in range(steps):
                    # Stationary noise: failure rate p on the believed-good arm
                    r = 1.0 if env_rng.random() < (1.0 - p_noise) else -1.0
                    K = dempster_conflict(belief, disbelief, r)
                    gate.observe(K, belief=belief)
                trigs.append(gate.triggers)

                # --- Detection delay after a silent flip (conflict rate jumps) ---
                env_rng2 = np.random.default_rng(12000 + 100 * ip + seed)
                gate2 = CUSUMGate(delta=delta, H=H_val, confidence_min=0.55)
                for t in range(80):
                    r = 1.0 if env_rng2.random() < (1.0 - p_noise) else -1.0
                    gate2.observe(dempster_conflict(belief, disbelief, r), belief=belief)
                gate2.triggers = 0
                gate2.reset()
                # Post-flip: old arm now fails often (Hamming ≥ n/2 mismatch proxy)
                post_fail = min(0.85, max(0.50, 0.50 + p_noise))
                detected_at = detect_steps
                for t in range(detect_steps):
                    r = 1.0 if env_rng2.random() < (1.0 - post_fail) else -1.0
                    fired = gate2.observe(
                        dempster_conflict(belief, disbelief, r), belief=belief
                    )
                    if fired:
                        detected_at = t + 1
                        break
                delays.append(detected_at)

            fa_grid[ip, ih] = float(np.mean(trigs))
            delay_grid[ip, ih] = float(np.mean(delays))
            detail_rows.append(
                {
                    "p": p_noise,
                    "H": H_val,
                    "delta": delta,
                    "expected_conflict_2p1p": expected_conflict_rate(p_noise),
                    "false_alarms_per_300": fa_grid[ip, ih],
                    "detection_delay": delay_grid[ip, ih],
                }
            )

    # Highlight the historical problematic cell
    if 0.15 in ps and 1.5 in Hs:
        ip = ps.index(0.15)
        ih = Hs.index(1.5)
        print(
            f"CUSUM FA at p=0.15, H=1.5 with calibrated δ={calibrated_delta(0.15, margin):.3f}: "
            f"{fa_grid[ip, ih]:.2f} false alarms / {steps} steps "
            f"(target: near-zero in the operating regime)"
        )

    return {
        "ps": ps,
        "Hs": Hs,
        "margin": margin,
        "fa_grid": fa_grid,
        "delay_grid": delay_grid,
        "rows": detail_rows,
    }


def run_v3(n_seeds: int = 40, phase_seeds: int = 30) -> Dict:
    scaling = run_scaling(n_seeds=n_seeds)
    phase = run_cusum_phase_diagram(n_seeds=phase_seeds)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(
        RESULTS_DIR / "v3_summary.json",
        {
            "benchmark": "v3",
            "scaling": scaling["rows"],
            "cusum_phase": {
                "ps": phase["ps"],
                "Hs": phase["Hs"],
                "margin": phase["margin"],
                "false_alarm_grid": phase["fa_grid"].tolist(),
                "detection_delay_grid": phase["delay_grid"].tolist(),
                "rows": phase["rows"],
            },
        },
    )
    save_csv(
        RESULTS_DIR / "v3_scaling.csv",
        scaling["rows"],
        [
            "n",
            "states",
            "flip_interval",
            "t_steps",
            "n_seeds",
            "noise_p",
            "flat_acc_pct",
            "flat_acc_pct_se",
            "flat_recovery",
            "bit_acc_pct",
            "bit_acc_pct_se",
            "bit_recovery",
            "dts_acc_pct",
            "swucb_acc_pct",
        ],
    )
    save_csv(
        RESULTS_DIR / "v3_cusum_phase.csv",
        phase["rows"],
        [
            "p",
            "H",
            "delta",
            "expected_conflict_2p1p",
            "false_alarms_per_300",
            "detection_delay",
        ],
    )

    # Plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=150)
    states = scaling["states"]
    ax1.plot(
        states,
        scaling["flat_rec"],
        "o--",
        color="#a855f7",
        linewidth=2.2,
        markersize=8,
        label="Flat Evidential+K + Rand Perm — O(2ⁿ)",
    )
    ax1.plot(
        states,
        scaling["bit_rec"],
        "s-",
        color="#10b981",
        linewidth=2.6,
        markersize=8,
        label="Bit-Factorized Afa F₂ⁿ + residual RLS — O(n)",
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(states)
    ax1.set_xticklabels(["n=4\n(16 states)", "n=6\n(64 states)", "n=8\n(256 = Full Afa)"])
    ax1.set_ylabel("Post-Flip Recovery Time (steps, lower is better)")
    ax1.set_title("Scaling Separation: O(n) vs O(2ⁿ) Recovery", fontsize=11, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)
    for x, y1, y2 in zip(states, scaling["flat_rec"], scaling["bit_rec"]):
        ax1.annotate(
            f"{y1:.1f}",
            (x, y1),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            color="#7e22ce",
            fontsize=8.5,
        )
        ax1.annotate(
            f"{y2:.1f}",
            (x, y2),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            color="#047857",
            fontsize=8.5,
        )

    im = ax2.imshow(phase["fa_grid"], origin="lower", aspect="auto", cmap="magma_r")
    ax2.set_xticks(range(len(phase["Hs"])))
    ax2.set_xticklabels([str(h) for h in phase["Hs"]])
    ax2.set_yticks(range(len(phase["ps"])))
    ax2.set_yticklabels([f"{p:.2f}" for p in phase["ps"]])
    ax2.set_xlabel("CUSUM Threshold H")
    ax2.set_ylabel("Stationary Noise Rate p")
    ax2.set_title(
        "Calibrated CUSUM Phase Diagram\n(Mean False Alarms / 300 Stationary Steps)",
        fontsize=10.5,
        fontweight="bold",
    )
    vmax = float(np.max(phase["fa_grid"])) if np.max(phase["fa_grid"]) > 0 else 1.0
    for i in range(len(phase["ps"])):
        for j in range(len(phase["Hs"])):
            val = phase["fa_grid"][i, j]
            col = "white" if val > vmax * 0.55 else "black"
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", color=col, fontsize=7.5)
    cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("False Alarms / 300 steps", fontsize=8.5)

    plt.tight_layout()
    fig_path = RESULTS_DIR / "v3_scaling.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Extra delay heatmap
    fig2, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    im2 = ax.imshow(phase["delay_grid"], origin="lower", aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(phase["Hs"])))
    ax.set_xticklabels([str(h) for h in phase["Hs"]])
    ax.set_yticks(range(len(phase["ps"])))
    ax.set_yticklabels([f"{p:.2f}" for p in phase["ps"]])
    ax.set_xlabel("CUSUM Threshold H")
    ax.set_ylabel("Stationary Noise Rate p")
    ax.set_title("Post-Flip Detection Delay (steps)", fontsize=11, fontweight="bold")
    for i in range(len(phase["ps"])):
        for j in range(len(phase["Hs"])):
            ax.text(
                j,
                i,
                f"{phase['delay_grid'][i, j]:.0f}",
                ha="center",
                va="center",
                color="white",
                fontsize=7.5,
            )
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="Detection delay (steps)")
    plt.tight_layout()
    delay_path = RESULTS_DIR / "v3_cusum_delay.png"
    fig2.savefig(delay_path, dpi=150)
    plt.close(fig2)

    print(f"Saved v3 plots to {fig_path} and {delay_path}")
    print("\nScaling table:")
    print(
        format_table(
            scaling["rows"],
            [
                ("n", "n", "d"),
                ("flat_acc_pct", "Flat Acc %", ".2f"),
                ("bit_acc_pct", "Bit Acc %", ".2f"),
                ("flat_recovery", "Flat Rec", ".1f"),
                ("bit_recovery", "Bit Rec", ".1f"),
                ("dts_acc_pct", "DTS Acc %", ".2f"),
                ("swucb_acc_pct", "SW-UCB %", ".2f"),
            ],
        )
    )
    return {"scaling": scaling, "phase": phase, "figure": str(fig_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--phase-seeds", type=int, default=30)
    args = parser.parse_args()
    run_v3(n_seeds=args.seeds, phase_seeds=args.phase_seeds)


if __name__ == "__main__":
    main()
