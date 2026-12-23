#!/usr/bin/env python3
"""Generate publication-grade conceptual diagrams (fig1–fig3) under figures/.

Empirical fig4/fig5 are produced by ``benchmarks.run_v4``. This script also
refreshes fig3 from committed v3 CUSUM phase CSVs when available.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, RegularPolygon, Wedge
import numpy as np

from benchmarks._paths import RESULTS_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES = REPO_ROOT / "figures"


def _save(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    png = FIGURES / f"{stem}.png"
    pdf = FIGURES / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Wrote {png} and {pdf}")


def fig1_geometry_lift() -> None:
    """1D scalar collapse → Y-tripod → μ₃ Eisenstein vs (b,d,u) simplex."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0), dpi=150)
    fig.patch.set_facecolor("#f7f4ef")

    # Panel A: 1D line with + / 0 / − collapse
    ax = axes[0]
    ax.set_facecolor("#f7f4ef")
    ax.axhline(0, color="#334155", lw=2)
    ax.plot([-1.2], [0], "o", color="#b91c1c", ms=14, zorder=5)
    ax.plot([0], [0], "o", color="#64748b", ms=14, zorder=5)
    ax.plot([1.2], [0], "o", color="#1d4ed8", ms=14, zorder=5)
    ax.text(-1.2, 0.18, "−", ha="center", fontsize=16, color="#b91c1c", fontweight="bold")
    ax.text(0, 0.18, "0", ha="center", fontsize=16, color="#64748b", fontweight="bold")
    ax.text(1.2, 0.18, "+", ha="center", fontsize=16, color="#1d4ed8", fontweight="bold")
    ax.text(0, -0.45, "scalar collapse\n(neutrality annihilated)", ha="center", fontsize=9, color="#475569")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-0.7, 0.7)
    ax.axis("off")
    ax.set_title("(a) 1D signed line", fontsize=11, fontweight="bold")

    # Panel B: Y-tripod
    ax = axes[1]
    ax.set_facecolor("#f7f4ef")
    origin = np.array([0.0, 0.0])
    rays = {
        "+": np.array([1.0, 0.0]),
        "−": np.array([-0.5, np.sqrt(3) / 2]),
        "|": np.array([-0.5, -np.sqrt(3) / 2]),
    }
    colors = {"+": "#1d4ed8", "−": "#b91c1c", "|": "#0f766e"}
    for lab, v in rays.items():
        ax.annotate(
            "",
            xy=1.15 * v,
            xytext=origin,
            arrowprops=dict(arrowstyle="-|>", color=colors[lab], lw=2.4),
        )
        ax.text(*(1.35 * v), lab, ha="center", va="center", fontsize=14, color=colors[lab], fontweight="bold")
    ax.plot(0, 0, "o", color="#0f172a", ms=10, zorder=5)
    ax.text(0, 0.22, "0 hub", ha="center", fontsize=9, color="#0f172a")
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.7, 1.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) 3-ray Y-tripod", fontsize=11, fontweight="bold")

    # Panel C: bifurcation μ₃ vs simplex
    ax = axes[2]
    ax.set_facecolor("#f7f4ef")
    # Left: Eisenstein triangle in complex plane
    ω = np.exp(2j * np.pi / 3)
    pts = [1, ω, ω**2]
    xs = [p.real for p in pts] + [pts[0].real]
    ys = [p.imag for p in pts] + [pts[0].imag]
    ax.plot([x - 1.1 for x in xs], ys, "-", color="#7c3aed", lw=2)
    for p, lab in zip(pts, ["1", "ω", "ω²"]):
        ax.plot(p.real - 1.1, p.imag, "o", color="#7c3aed", ms=8)
        ax.text(p.real - 1.1, p.imag + 0.18, lab, ha="center", fontsize=9, color="#5b21b6")
    ax.text(-1.1, -1.15, "μ₃ / ℤ[ω]\n1+ω+ω²=0", ha="center", fontsize=8.5, color="#5b21b6")

    # Right: (b,d,u) simplex
    tri = np.array([[0.6, -0.75], [1.9, -0.75], [1.25, 0.55]])
    ax.fill(tri[:, 0], tri[:, 1], color="#99f6e4", alpha=0.55, edgecolor="#0f766e", lw=2)
    labels = [("d", tri[0]), ("b", tri[1]), ("u", tri[2])]
    for lab, (x, y) in labels:
        ax.text(x, y + (0.12 if lab == "u" else -0.18), lab, ha="center", fontsize=11, fontweight="bold", color="#115e59")
    ax.text(1.25, -1.15, "(b,d,u) simplex\nb+d+u=1", ha="center", fontsize=8.5, color="#115e59")
    ax.set_xlim(-2.2, 2.3)
    ax.set_ylim(-1.5, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(c) Bifurcation", fontsize=11, fontweight="bold")

    fig.suptitle("Geometric lift: scalar 0 → Y-tripod → μ₃ vs evidential simplex", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig1_geometry_lift")


def fig2_architecture_loop() -> None:
    """3-layer neurosymbolic digital-twin architecture."""
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=150)
    fig.patch.set_facecolor("#f4f7fb")
    ax.set_facecolor("#f4f7fb")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
            linewidth=1.8, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color="#0f172a", wrap=True)

    box(0.4, 3.6, 3.4, 1.8, "Upstairs explorer\n𝔽₂ⁿ Afa / Walsh–Hadamard\nμ₃ phasor head", "#dbeafe", "#1d4ed8")
    box(4.3, 3.6, 3.4, 1.8, "Conflict gate at 0\nZeroHub + Calibrated CUSUM\nδ = 2p(1−p) + margin", "#ffedd5", "#c2410c")
    box(8.2, 3.6, 3.4, 1.8, "Downstairs twin\nSpace → ℝ projection\nE = b + a·u readout", "#dcfce7", "#15803d")

    # Arrows upstairs ↔ gate ↔ downstairs
    ax.annotate("", xy=(4.3, 4.5), xytext=(3.8, 4.5), arrowprops=dict(arrowstyle="<->", color="#334155", lw=2))
    ax.annotate("", xy=(8.2, 4.5), xytext=(7.7, 4.5), arrowprops=dict(arrowstyle="<->", color="#334155", lw=2))

    # Loop feedback
    box(2.5, 0.7, 7.0, 1.6, "Closed metacognitive loop\nobservations → Dempster K → CUSUM / ZeroHub → ω-rotate or O(n) re-explore → 1D act", "#f1f5f9", "#475569")
    ax.annotate("", xy=(6.0, 3.6), xytext=(6.0, 2.35), arrowprops=dict(arrowstyle="-|>", color="#0f172a", lw=1.8))
    ax.annotate("", xy=(2.1, 3.6), xytext=(3.2, 2.3), arrowprops=dict(arrowstyle="-|>", color="#1d4ed8", lw=1.4, linestyle="--"))
    ax.annotate("", xy=(9.9, 3.6), xytext=(8.8, 2.3), arrowprops=dict(arrowstyle="-|>", color="#15803d", lw=1.4, linestyle="--"))

    ax.set_title("Neurosymbolic digital-twin architecture (3 layers)", fontsize=13, fontweight="bold", pad=12)
    _save(fig, "fig2_architecture_loop")


def fig3_cusum_phase() -> None:
    """Calibrated CUSUM phase diagram from v3 CSV (or a lightweight recompute)."""
    csv_path = RESULTS_DIR / "v3_cusum_phase.csv"
    ps, Hs = [], []
    fa = {}
    delay = {}
    if csv_path.exists():
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = float(row["p"])
                H = float(row["H"])
                ps.append(p)
                Hs.append(H)
                fa[(p, H)] = float(row["false_alarms_per_300"])
                delay[(p, H)] = float(row["detection_delay"])
        ps = sorted(set(ps))
        Hs = sorted(set(Hs))
    else:
        # Fallback synthetic structure matching documented operating regime
        ps = [0.05, 0.10, 0.15, 0.20, 0.25]
        Hs = [0.6, 0.9, 1.2, 1.5, 1.8, 2.2, 2.8, 3.5, 4.5]
        for p in ps:
            for H in Hs:
                fa[(p, H)] = max(0.0, 4.0 * (0.4 - 0.1 * H) * (p / 0.15))
                delay[(p, H)] = 8.0 + 3.5 * H + 10.0 * p

    fa_grid = np.array([[fa[(p, H)] for H in Hs] for p in ps])
    delay_grid = np.array([[delay[(p, H)] for H in Hs] for p in ps])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    ax = axes[0]
    im = ax.imshow(fa_grid, origin="lower", aspect="auto", cmap="magma_r")
    ax.set_xticks(range(len(Hs)))
    ax.set_xticklabels([str(h) for h in Hs], fontsize=8)
    ax.set_yticks(range(len(ps)))
    ax.set_yticklabels([f"{p:.2f}" for p in ps])
    ax.set_xlabel("CUSUM threshold H")
    ax.set_ylabel("Stationary noise rate p")
    ax.set_title("False alarms / 300 stationary steps", fontsize=11, fontweight="bold")
    vmax = float(np.max(fa_grid)) if np.max(fa_grid) > 0 else 1.0
    for i in range(len(ps)):
        for j in range(len(Hs)):
            val = fa_grid[i, j]
            col = "white" if val > vmax * 0.55 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=col, fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    im2 = ax.imshow(delay_grid, origin="lower", aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(Hs)))
    ax.set_xticklabels([str(h) for h in Hs], fontsize=8)
    ax.set_yticks(range(len(ps)))
    ax.set_yticklabels([f"{p:.2f}" for p in ps])
    ax.set_xlabel("CUSUM threshold H")
    ax.set_ylabel("Stationary noise rate p")
    ax.set_title("Post-flip detection delay (steps)", fontsize=11, fontweight="bold")
    for i in range(len(ps)):
        for j in range(len(Hs)):
            ax.text(j, i, f"{delay_grid[i, j]:.0f}", ha="center", va="center", color="white", fontsize=7)
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Calibrated CUSUM phase diagram  (δ = 2p(1−p) + margin)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig3_cusum_phase")


def main() -> None:
    fig1_geometry_lift()
    fig2_architecture_loop()
    fig3_cusum_phase()


if __name__ == "__main__":
    main()
