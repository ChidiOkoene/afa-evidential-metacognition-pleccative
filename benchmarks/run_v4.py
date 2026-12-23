#!/usr/bin/env python3
"""Reproduce benchmark v4: Walsh–Hadamard / hierarchical Afa scaling, CUSUM-gated
μ₃ router, and Coupled Semidirect hysteretic-loop expressiveness.

Open problems addressed (post-PR-1 audit)
----------------------------------------
1. **n=8 SNR starvation**: orthogonal Walsh–Hadamard half-space probes + Igbo
   *Afa* ``𝔽₂⁴ × 𝔽₂⁴`` hierarchical explorer, with hard RLS covariance reset
   on CUSUM fire.
2. **C₃ plateau over-triggering**: gate μ₃'s 120° ω-rotation behind calibrated
   CUSUM ``δ = 2p(1-p) + margin``.
3. **Hamilton expressiveness**: CoupledPleccative ``ℝ_{≥0} ⋊ C₃`` vs memoryless
   and passive ``(state, tag)`` baselines on HystereticLoopEnv.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from afa_metacog.baselines import DiscountedTSAgent, EpsGreedyAgent, SlidingWindowUCB, UCB1Agent
from afa_metacog.environments import (
    hamming,
    make_cyclic_c3_schedule,
    make_hysteretic_reward_table,
    make_scaling_schedule,
    precompute_reward_table,
    recovery_time,
    reward_prob_linear,
)
from afa_metacog.explorer import (
    BitFactorizedAfaAgent,
    FlatEvidentialExplorer,
    make_v4_scaling_agent,
)
from afa_metacog.metrics import collect_recoveries, format_table, save_csv, save_json, summarize_agent
from afa_metacog.routers import (
    CoupledSemidirectController,
    EvidentialC3Explorer,
    Mu3CUSUMGatedRouter,
    Mu3IndicativeRouter,
    PassiveTagBaseline,
)
from benchmarks._paths import RESULTS_DIR
from benchmarks.run_pleccative_cyclic import (
    FLIP_INTERVAL as C3_FLIP,
    T_STEPS as C3_STEPS,
    EvidentialC3Explorer as CyclicEvidentialC3,
    Mu3IndicativeRouter as CyclicMu3,
    build_agents as build_c3_agents_v1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "figures"


def flip_interval_for(n: int) -> int:
    return int(max(150, 25 * n))


def normalized_regret(actions: np.ndarray, goods: np.ndarray, n: int, noise_p: float) -> float:
    """Mean normalized cumulative regret under the linear match-fraction twin."""
    # Instantaneous regret ∝ hamming / n; normalize by max Hamming regret (=1)
    ham = np.array([hamming(int(a), int(g)) for a, g in zip(actions, goods)], dtype=float)
    return float(np.mean(ham / float(n)))


def bit_hamming_accuracy(actions: np.ndarray, goods: np.ndarray, n: int) -> float:
    ham = np.array([hamming(int(a), int(g)) for a, g in zip(actions, goods)], dtype=float)
    return float(np.mean(1.0 - ham / float(n)))


def run_scaling_v4(
    ns: List[int] | None = None,
    n_seeds: int = 40,
    noise_p: float = 0.12,
    long_flip: int = 400,
) -> Dict:
    if ns is None:
        ns = [4, 6, 8]

    rows = []
    print("=== v4 SCALING: Walsh–Hadamard / Hierarchical Afa vs Flat / DTS / SW-UCB ===")

    for n in ns:
        for horizon_name, flip_interval in (
            ("standard", flip_interval_for(n)),
            ("long", int(long_flip)),
        ):
            t_steps = flip_interval * 4
            metrics = {
                "flat": {"acc": [], "bit_acc": [], "rec": [], "regret": []},
                "bit_v3": {"acc": [], "bit_acc": [], "rec": [], "regret": []},
                "v4": {"acc": [], "bit_acc": [], "rec": [], "regret": []},
                "hier": {"acc": [], "bit_acc": [], "rec": [], "regret": []},
                "dts": {"acc": [], "bit_acc": [], "rec": [], "regret": []},
                "swucb": {"acc": [], "bit_acc": [], "rec": [], "regret": []},
            }

            for seed in range(n_seeds):
                env_rng = np.random.default_rng(3000 * n + seed + (0 if horizon_name == "standard" else 17))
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
                    "bit_v3": BitFactorizedAfaAgent(
                        n,
                        noise_p=noise_p,
                        cusum_H=3.0,
                        local_k=8 if n <= 6 else 10,
                        explore_mult=7.0,
                    ),
                    "v4": make_v4_scaling_agent(
                        n, noise_p=noise_p, cusum_H=3.0, local_k=8 if n <= 6 else 10
                    ),
                    "dts": DiscountedTSAgent(1 << n, gamma=0.92),
                    "swucb": SlidingWindowUCB(1 << n, window=50),
                }
                if n == 8:
                    agents["hier"] = make_v4_scaling_agent(
                        8,
                        noise_p=noise_p,
                        cusum_H=3.0,
                        local_k=10,
                        hierarchical=True,
                    )

                for key, ag in agents.items():
                    ag_rng = np.random.default_rng(9000 * n + seed + hash(key) % 1000)
                    seq = np.zeros(t_steps)
                    acts = np.zeros(t_steps, dtype=int)
                    goods = np.zeros(t_steps, dtype=int)
                    for t in range(t_steps):
                        good = regimes[t // flip_interval]
                        a = ag.select(ag_rng)
                        r = reward_table[t, a]
                        if key in ("flat", "bit_v3", "v4", "hier"):
                            ag.update(a, r, ag_rng)
                        else:
                            ag.update(a, r)
                        acts[t] = a
                        goods[t] = good
                        if a == good:
                            seq[t] = 1.0
                    metrics[key]["acc"].append(float(np.mean(seq)))
                    metrics[key]["bit_acc"].append(bit_hamming_accuracy(acts, goods, n))
                    metrics[key]["regret"].append(normalized_regret(acts, goods, n, noise_p))
                    for flip_idx in range(1, t_steps // flip_interval):
                        start = flip_idx * flip_interval
                        metrics[key]["rec"].append(
                            recovery_time(seq, start, flip_interval)
                        )

            def pack(key: str) -> Dict[str, float]:
                acc = np.asarray(metrics[key]["acc"])
                bit = np.asarray(metrics[key]["bit_acc"])
                rec = np.asarray(metrics[key]["rec"])
                reg = np.asarray(metrics[key]["regret"])
                return {
                    "exact_acc_pct": float(100 * np.mean(acc)),
                    "exact_acc_pct_se": float(100 * np.std(acc) / np.sqrt(n_seeds)),
                    "bit_acc_pct": float(100 * np.mean(bit)),
                    "bit_acc_pct_se": float(100 * np.std(bit) / np.sqrt(n_seeds)),
                    "recovery": float(np.mean(rec)),
                    "recovery_se": float(np.std(rec) / np.sqrt(max(1, len(rec)))),
                    "norm_regret": float(np.mean(reg)),
                    "norm_regret_se": float(np.std(reg) / np.sqrt(n_seeds)),
                }

            keys = ["flat", "bit_v3", "v4", "dts", "swucb"] + (["hier"] if n == 8 else [])
            packed = {k: pack(k) for k in keys}
            row = {
                "n": n,
                "states": 1 << n,
                "horizon": horizon_name,
                "flip_interval": flip_interval,
                "t_steps": t_steps,
                "n_seeds": n_seeds,
                "noise_p": noise_p,
                "agent_v4": "walsh_hadamard",
            }
            for key, prefix in (
                ("flat", "flat"),
                ("bit_v3", "bit_v3"),
                ("v4", "v4"),
                ("dts", "dts"),
                ("swucb", "swucb"),
                ("hier", "hier"),
            ):
                if key not in packed:
                    continue
                for metric, val in packed[key].items():
                    row[f"{prefix}_{metric}"] = val
            rows.append(row)
            hier_txt = ""
            if "hier" in packed:
                hier_txt = f" Hier {packed['hier']['exact_acc_pct']:5.2f}%"
            print(
                f"n={n} ({1<<n:>3}) [{horizon_name:<8}] | "
                f"Flat {packed['flat']['exact_acc_pct']:5.2f}% "
                f"BitV3 {packed['bit_v3']['exact_acc_pct']:5.2f}% "
                f"V4 {packed['v4']['exact_acc_pct']:5.2f}% "
                f"(bit {packed['v4']['bit_acc_pct']:5.2f}%) "
                f"Rec {packed['v4']['recovery']:6.1f} |"
                f"{hier_txt} "
                f"DTS {packed['dts']['exact_acc_pct']:5.2f}% "
                f"SW {packed['swucb']['exact_acc_pct']:5.2f}%"
            )

    return {"rows": rows}


def run_c3_cusum_gated(n_seeds: int = 80) -> Dict:
    """CUSUM-gated μ₃ + ZeroHub vs EMA μ₃ and 1D baselines on the C₃ cyclic regime."""
    print("\n=== v4 C₃: CUSUM-gated μ₃ + ZeroHub ===")
    agents_spec = build_c3_agents_v1() + [
        ("μ₃ + ZeroHub + CUSUM gate", lambda: Mu3CUSUMGatedRouter()),
    ]
    # Deduplicate if build already somehow includes it
    seen = set()
    uniq = []
    for name, ctor in agents_spec:
        if name in seen:
            continue
        seen.add(name)
        uniq.append((name, ctor))
    agents_spec = uniq

    acc_curves = {name: np.zeros((n_seeds, C3_STEPS)) for name, _ in agents_spec}
    persev_errors = {name: [] for name, _ in agents_spec}
    ambig_picks = {name: [] for name, _ in agents_spec}
    recovery_times = {name: [] for name, _ in agents_spec}
    trigger_counts = {name: [] for name, _ in agents_spec}

    for seed in range(n_seeds):
        env_rng = np.random.default_rng(4000 + seed)
        regimes = make_cyclic_c3_schedule(
            t_steps=C3_STEPS,
            flip_interval=C3_FLIP,
            start_phase=int(env_rng.integers(3)),
        )
        reward_table = precompute_reward_table(env_rng, regimes, C3_STEPS, C3_FLIP)

        for name, ctor in agents_spec:
            agent = ctor()
            ag_rng = np.random.default_rng(11000 + seed)
            persev = 0
            ambig_cnt = 0
            correct_seq = np.zeros(C3_STEPS)

            for t in range(C3_STEPS):
                reg_idx = t // C3_FLIP
                good = regimes[reg_idx].good
                ambig = regimes[reg_idx].ambig
                prev_good = regimes[reg_idx - 1].good if reg_idx > 0 else -1

                a = agent.select(ag_rng)
                r = reward_table[t, a]
                if isinstance(
                    agent,
                    (
                        CyclicEvidentialC3,
                        CyclicMu3,
                        EvidentialC3Explorer,
                        Mu3IndicativeRouter,
                        Mu3CUSUMGatedRouter,
                    ),
                ):
                    agent.update(a, r, ag_rng)
                else:
                    agent.update(a, r)

                if a == good:
                    correct_seq[t] = 1.0
                if reg_idx > 0 and (t % C3_FLIP) < 30 and a == prev_good:
                    persev += 1
                if a in ambig:
                    ambig_cnt += 1

            acc_curves[name][seed] = correct_seq
            persev_errors[name].append(persev)
            ambig_picks[name].append(ambig_cnt)
            recovery_times[name].extend(
                collect_recoveries(correct_seq, C3_STEPS, C3_FLIP)
            )
            trigger_counts[name].append(float(getattr(agent, "triggers", 0)))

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
        print(
            f"{name:<36} Acc {row['opt_acc_pct']:5.2f}%  "
            f"Rec {row['post_flip_recovery']:5.1f}  "
            f"Persev {row['persev_errors']:5.1f}  "
            f"Trig {row['mean_triggers']:5.1f}"
        )

    return {"rows": rows, "acc_curves": acc_curves, "n_seeds": n_seeds}


def run_hysteresis(
    n_seeds: int = 60,
    t_steps: int = 480,
    crossing_every: int = 80,
    dwell: int = 30,
) -> Dict:
    """Coupled semidirect vs memoryless & passive baselines on HystereticLoopEnv."""
    print("\n=== v4 HYSTERETIC LOOP: Coupled ℝ≥0 ⋊ C₃ expressiveness ===")
    agents_spec = [
        ("1D ε-Greedy", lambda: EpsGreedyAgent(3, eps=0.1, alpha=0.25)),
        ("1D UCB1", lambda: UCB1Agent(3, c=1.0)),
        ("Passive (state, tag)", lambda: PassiveTagBaseline(3)),
        ("Coupled ℝ≥0 ⋊ C₃", lambda: CoupledSemidirectController(dwell_probe=dwell)),
    ]

    acc_curves = {name: np.zeros((n_seeds, t_steps)) for name, _ in agents_spec}
    recovery_times = {name: [] for name, _ in agents_spec}
    wind_final = {name: [] for name, _ in agents_spec}

    for seed in range(n_seeds):
        env_rng = np.random.default_rng(5000 + seed)
        table, optimal, cross_times = make_hysteretic_reward_table(
            env_rng,
            t_steps=t_steps,
            crossing_every=crossing_every,
            dwell=dwell,
            start_sigma=1 if seed % 2 == 0 else -1,
        )
        for name, ctor in agents_spec:
            agent = ctor()
            ag_rng = np.random.default_rng(13000 + seed)
            correct = np.zeros(t_steps)
            for t in range(t_steps):
                a = agent.select(ag_rng)
                r = table[t, a]
                if isinstance(agent, (PassiveTagBaseline, CoupledSemidirectController)):
                    agent.update(a, r, ag_rng)
                else:
                    agent.update(a, r)
                if a == int(optimal[t]):
                    correct[t] = 1.0
            acc_curves[name][seed] = correct
            # Recovery after each crossing
            for ct in cross_times:
                if ct + 20 < t_steps:
                    recovery_times[name].append(
                        recovery_time(correct, ct, min(crossing_every, t_steps - ct))
                    )
            wind_final[name].append(float(getattr(agent, "winding", 0)))

    rows = []
    for name, _ in agents_spec:
        row = summarize_agent(name, acc_curves[name], recovery_times[name] or [0.0])
        row["mean_abs_winding"] = float(np.mean(np.abs(wind_final[name])))
        rows.append(row)
        print(
            f"{name:<22} Acc {row['opt_acc_pct']:5.2f}%  "
            f"Rec {row['post_flip_recovery']:5.1f}  "
            f"|w| {row['mean_abs_winding']:5.1f}"
        )
    return {"rows": rows, "acc_curves": acc_curves, "n_seeds": n_seeds, "t_steps": t_steps}


def _plot_scaling(scaling: Dict, out_png: Path, out_pdf: Path) -> None:
    std_rows = [r for r in scaling["rows"] if r["horizon"] == "standard"]
    long_rows = [r for r in scaling["rows"] if r["horizon"] == "long"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)

    def _xy(rows, key):
        xs = [r["states"] for r in rows]
        ys = [r[key] for r in rows]
        return xs, ys

    ax = axes[0]
    for rows, ls, label_sfx in ((std_rows, "-", "std"), (long_rows, "--", "T=400")):
        if not rows:
            continue
        xs, ys = _xy(rows, "v4_bit_acc_pct")
        ax.plot(xs, ys, "s" + ls, color="#0f766e", lw=2.2, label=f"V4 bit-acc ({label_sfx})")
        xs, ys = _xy(rows, "flat_bit_acc_pct")
        ax.plot(xs, ys, "o" + ls, color="#7c3aed", lw=1.8, alpha=0.85, label=f"Flat bit-acc ({label_sfx})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("States (2ⁿ)")
    ax.set_ylabel("Per-bit Hamming accuracy %")
    ax.set_title("Per-bit accuracy")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)

    ax = axes[1]
    for rows, ls, label_sfx in ((std_rows, "-", "std"), (long_rows, "--", "T=400")):
        if not rows:
            continue
        xs, ys = _xy(rows, "v4_exact_acc_pct")
        ax.plot(xs, ys, "s" + ls, color="#0f766e", lw=2.2, label=f"V4 exact ({label_sfx})")
        xs, ys = _xy(rows, "bit_v3_exact_acc_pct")
        ax.plot(xs, ys, "^" + ls, color="#ca8a04", lw=1.8, label=f"Bit-V3 exact ({label_sfx})")
        xs, ys = _xy(rows, "flat_exact_acc_pct")
        ax.plot(xs, ys, "o" + ls, color="#7c3aed", lw=1.8, alpha=0.85, label=f"Flat exact ({label_sfx})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("States (2ⁿ)")
    ax.set_ylabel("Exact-match accuracy %")
    ax.set_title("Exact-match accuracy")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)

    ax = axes[2]
    if std_rows:
        xs, ys = _xy(std_rows, "v4_recovery")
        ax.plot(xs, ys, "s-", color="#0f766e", lw=2.4, label="V4 Walsh/Hier Afa")
        xs, ys = _xy(std_rows, "flat_recovery")
        ax.plot(xs, ys, "o--", color="#7c3aed", lw=2.0, label="Flat Evidential")
        xs, ys = _xy(std_rows, "dts_recovery")
        ax.plot(xs, ys, "d:", color="#b91c1c", lw=1.6, label="Discounted TS")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("States (2ⁿ)")
    ax.set_ylabel("Post-flip recovery (steps)")
    ax.set_title("Recovery scaling")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)

    fig.suptitle("v4 scaling: Walsh–Hadamard / Hierarchical Afa", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def _plot_c3_hysteresis(c3: Dict, hyst: Dict, out_png: Path, out_pdf: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)

    ax = axes[0]
    rows = c3["rows"]
    # Focus on key agents
    focus = [
        "1D ε-Greedy",
        "μ₃ + Indicative-Zero router",
        "μ₃ + ZeroHub + CUSUM gate",
    ]
    names = [r["agent"] for r in rows if r["agent"] in focus]
    # Keep order of focus
    names = [n for n in focus if n in names]
    row_by = {r["agent"]: r for r in rows}
    x = np.arange(len(names))
    accs = [row_by[n]["opt_acc_pct"] for n in names]
    recs = [row_by[n]["post_flip_recovery"] for n in names]
    persevs = [row_by[n]["persev_errors"] for n in names]
    w = 0.25
    ax.bar(x - w, accs, width=w, label="Opt Acc %", color="#1d4ed8")
    ax.bar(x, recs, width=w, label="Recovery steps", color="#c2410c")
    ax.bar(x + w, persevs, width=w, label="Persev errors", color="#64748b")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [n.replace(" + ", "\n+ ").replace(" router", "") for n in names], fontsize=8
    )
    ax.set_title("(a) CUSUM-gated μ₃ closes the C₃ gap")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    hrows = hyst["rows"]
    names = [r["agent"] for r in hrows]
    x = np.arange(len(names))
    accs = [r["opt_acc_pct"] for r in hrows]
    recs = [r["post_flip_recovery"] for r in hrows]
    ax.bar(x - 0.2, accs, width=0.4, label="Opt Acc %", color="#0f766e")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, recs, width=0.4, label="Recovery", color="#a16207", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    ax.set_ylabel("Opt Acc %")
    ax2.set_ylabel("Recovery steps")
    ax.set_title("(b) Coupled ℝ≥0 ⋊ C₃ on hysteretic loop")
    ax.legend(loc="upper left", fontsize=7)
    ax2.legend(loc="upper right", fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def run_v4(
    n_seeds: int = 40,
    c3_seeds: int = 80,
    hyst_seeds: int = 60,
    long_flip: int = 400,
) -> Dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    scaling = run_scaling_v4(n_seeds=n_seeds, long_flip=long_flip)
    c3 = run_c3_cusum_gated(n_seeds=c3_seeds)
    hyst = run_hysteresis(n_seeds=hyst_seeds)

    save_json(
        RESULTS_DIR / "v4_summary.json",
        {
            "benchmark": "v4",
            "scaling": scaling["rows"],
            "c3_cusum_gated": c3["rows"],
            "hysteresis": hyst["rows"],
        },
    )
    save_csv(
        RESULTS_DIR / "v4_scaling.csv",
        scaling["rows"],
        [
            "n",
            "states",
            "horizon",
            "flip_interval",
            "t_steps",
            "n_seeds",
            "agent_v4",
            "v4_exact_acc_pct",
            "v4_bit_acc_pct",
            "v4_recovery",
            "v4_norm_regret",
            "flat_exact_acc_pct",
            "bit_v3_exact_acc_pct",
            "dts_exact_acc_pct",
            "swucb_exact_acc_pct",
        ],
    )
    save_csv(
        RESULTS_DIR / "v4_c3_cusum.csv",
        c3["rows"],
        [
            "agent",
            "opt_acc_pct",
            "opt_acc_pct_se",
            "post_flip_recovery",
            "persev_errors",
            "mean_triggers",
        ],
    )
    save_csv(
        RESULTS_DIR / "v4_hysteresis.csv",
        hyst["rows"],
        [
            "agent",
            "opt_acc_pct",
            "opt_acc_pct_se",
            "post_flip_recovery",
            "mean_abs_winding",
        ],
    )

    # Empirical publication figures (conceptual figs generated separately)
    fig4_png = FIGURES_DIR / "fig4_v4_scaling.png"
    fig4_pdf = FIGURES_DIR / "fig4_v4_scaling.pdf"
    _plot_scaling(scaling, fig4_png, fig4_pdf)

    fig5_png = FIGURES_DIR / "fig5_c3_and_hysteresis.png"
    fig5_pdf = FIGURES_DIR / "fig5_c3_and_hysteresis.pdf"
    _plot_c3_hysteresis(c3, hyst, fig5_png, fig5_pdf)

    # Also stash copies under results/ for the index
    import shutil

    for src in (fig4_png, fig5_png):
        shutil.copy2(src, RESULTS_DIR / src.name)

    print(f"Saved {fig4_png} and {fig5_png}")
    print("\nScaling (standard horizon):")
    std = [r for r in scaling["rows"] if r["horizon"] == "standard"]
    print(
        format_table(
            std,
            [
                ("n", "n", "d"),
                ("v4_bit_acc_pct", "V4 Bit %", ".2f"),
                ("v4_exact_acc_pct", "V4 Exact %", ".2f"),
                ("v4_recovery", "V4 Rec", ".1f"),
                ("flat_exact_acc_pct", "Flat Exact %", ".2f"),
                ("dts_exact_acc_pct", "DTS %", ".2f"),
            ],
        )
    )
    return {
        "scaling": scaling,
        "c3": c3,
        "hysteresis": hyst,
        "figures": [str(fig4_png), str(fig5_png)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--c3-seeds", type=int, default=80)
    parser.add_argument("--hyst-seeds", type=int, default=60)
    parser.add_argument("--long-flip", type=int, default=400)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.seeds = min(args.seeds, 6)
        args.c3_seeds = min(args.c3_seeds, 8)
        args.hyst_seeds = min(args.hyst_seeds, 8)
    run_v4(
        n_seeds=args.seeds,
        c3_seeds=args.c3_seeds,
        hyst_seeds=args.hyst_seeds,
        long_flip=args.long_flip,
    )


if __name__ == "__main__":
    main()
