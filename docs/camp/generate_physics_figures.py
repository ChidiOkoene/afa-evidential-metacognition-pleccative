import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT_DIR = "/workspace/ideation_camp_deliverables/physicist"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ==============================================================================
# FIGURE 1: 180-deg Bistable Ising Potential vs 120-deg Z3 / Potts Landscape
# ==============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.0, 1.15]})

    x = np.linspace(-1.68, 1.68, 400)
    V1 = -1.2 * x**2 + 0.6 * x**4
    ax1.plot(x, V1, color="#1f4e79", lw=2.6)
    ax1.fill_between(x, V1, np.min(V1) - 0.15, color="#d9e8f5", alpha=0.45)

    ax1.scatter([-1.0, 1.0], [-0.6, -0.6], color=["#c0392b", "#27ae60"], s=90, zorder=5, edgecolor="white", lw=1.2)
    ax1.scatter([0.0], [0.0], color="#34495e", s=85, zorder=5, edgecolor="white", lw=1.2)

    ax1.annotate("Negative well (−)\n180° pole", xy=(-1.0, -0.58), xytext=(-0.95, 0.25),
                 ha="center", fontsize=8.8, fontweight="bold", color="#c0392b",
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3))
    ax1.annotate("Positive well (+)\n0° pole", xy=(1.0, -0.58), xytext=(0.95, 0.25),
                 ha="center", fontsize=8.8, fontweight="bold", color="#27ae60",
                 arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.3))
    ax1.annotate("Unstable saddle (0)\n1D collapse point", xy=(0.0, 0.03), xytext=(0.0, 0.72),
                 ha="center", fontsize=8.8, fontweight="bold", color="#2c3e50",
                 arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.3))

    ax1.set_xlim(-1.72, 1.72)
    ax1.set_ylim(-0.78, 1.15)
    ax1.set_xlabel("Scalar State $x \\in \\mathbb{R}$")
    ax1.set_ylabel("Potential Energy $V(x)$")
    ax1.set_title("(a) 1D Binary Potential ($180^\\circ$ Ising / Cusp)")
    ax1.grid(True, linestyle="--", alpha=0.3)

    # Right panel: 2D Z3 potential with NO clipped white holes
    grid = np.linspace(-1.78, 1.78, 360)
    X, Y = np.meshgrid(grid, grid)
    Z = X + 1j * Y
    R2 = np.abs(Z)**2
    V2 = -1.2 * R2 + 0.55 * R2**2 - 0.55 * np.real(Z**3)
    vmin = float(np.min(V2))
    levels = np.linspace(vmin, 1.05, 28)

    cf = ax2.contourf(X, Y, V2, levels=levels, cmap="YlGnBu_r", alpha=0.90, extend="max")
    ax2.contour(X, Y, V2, levels=levels[::2], colors="#2c3e50", linewidths=0.45, alpha=0.42)

    angles = [0, 2 * np.pi / 3, 4 * np.pi / 3]
    labels = [("+ basin (0°)", "#1e8449", (1.28, 0.28)),
              ("− basin (120°)", "#c0392b", (-1.12, 1.48)),
              ("| basin (240°)", "#7d3c98", (-1.12, -1.48))]

    r_test = np.linspace(0.1, 1.7, 500)
    v_ray = -1.2 * r_test**2 + 0.55 * r_test**4 - 0.55 * r_test**3
    r_min = r_test[np.argmin(v_ray)]

    for ang, (txt, col, pos) in zip(angles, labels):
        ax2.plot([0, 1.65 * np.cos(ang)], [0, 1.65 * np.sin(ang)],
                 color=col, lw=1.7, ls="--", alpha=0.85)
        mx, my = r_min * np.cos(ang), r_min * np.sin(ang)
        ax2.scatter([mx], [my], color=col, s=95, zorder=6, edgecolor="white", lw=1.4)
        ax2.text(pos[0], pos[1], txt, color=col, fontsize=8.8, fontweight="bold",
                 ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92, lw=1.0))

    ax2.scatter([0], [0], color="#1b2631", s=90, zorder=7, edgecolor="white", lw=1.3)
    ax2.text(0.0, -0.26, "Triple-point\nhub (0)", ha="center", va="top", fontsize=8.3,
             fontweight="bold", color="#1b2631",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#1b2631", alpha=0.90, lw=0.9))

    cbar = fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Landau Potential $V(z)$", fontsize=9)
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.75, 1.75)
    ax2.set_ylim(-1.75, 1.75)
    ax2.set_xlabel("$\\mathrm{Re}(z)$")
    ax2.set_ylabel("$\\mathrm{Im}(z)$")
    ax2.set_title("(b) 2D $\\mathbb{Z}_3$ Potential ($120^\\circ$ Potts / Pleccative Basins)")

    fig.suptitle("Why $120^\\circ$ Symmetry Stabilizes Only in 2D: Binary Saddle vs. Three-Basin Landscape",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_physics_potential_landscape.{ext}"), dpi=300)
    plt.close(fig)

# ==============================================================================
# FIGURE 2: Three Physical Mechanisms at ZeroHub
# ==============================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))
    for ax in axes:
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.55, 1.45)
        ax.set_aspect("equal")
        ax.axis("off")

    # Panel A: Passive 1D Origin
    ax = axes[0]
    ax.set_title("(a) Classical 1D Line\nPassive Origin (Unique Exit)", pad=8)
    ax.annotate("", xy=(1.35, 0), xytext=(-1.35, 0),
                arrowprops=dict(arrowstyle="<->", color="#2c3e50", lw=2.2))
    ax.add_patch(Circle((0, 0), 0.17, fc="#ecf0f1", ec="#2c3e50", lw=2, zorder=5))
    ax.text(0, 0, "0", ha="center", va="center", fontweight="bold", fontsize=11, zorder=6)
    ax.text(-1.2, 0.24, "− arm", color="#c0392b", fontweight="bold", ha="center")
    ax.text(1.2, 0.24, "+ arm", color="#27ae60", fontweight="bold", ha="center")
    ax.annotate("", xy=(0.78, -0.38), xytext=(-0.78, -0.38),
                arrowprops=dict(arrowstyle="->", color="#2980b9", lw=2.2))
    ax.text(0, -0.62, "$-4 + 8 \\rightarrow +4$\nNo routing rule needed", ha="center", va="top",
            fontsize=8.8, color="#2980b9")

    # Panel B: Chiral 3-Port Circulator (clean spacing!)
    ax = axes[1]
    ax.set_title("(b) Chiral 3-Port Circulator\nSpinning ZeroHub ($\\mathcal{T}$-Broken)", pad=8)
    arms = [
        (np.deg2rad(30), "+ arm", "#27ae60", (1.16, 0.68)),
        (np.deg2rad(150), "− arm", "#c0392b", (-1.16, 0.68)),
        (np.deg2rad(270), "| arm", "#7d3c98", (0.36, -0.92)),
    ]
    for ang, lbl, col, tpos in arms:
        x1, y1 = 0.34 * np.cos(ang), 0.34 * np.sin(ang)
        x2, y2 = 1.05 * np.cos(ang), 1.05 * np.sin(ang)
        ax.plot([x1, x2], [y1, y2], color=col, lw=2.6)
        ax.text(tpos[0], tpos[1], lbl, color=col, fontweight="bold", ha="center", va="center", fontsize=9.2)

    ax.add_patch(Circle((0, 0), 0.34, fc="#fef9e7", ec="#d35400", lw=2.2, zorder=5))
    ax.text(0, 0.05, "0", ha="center", va="center", fontweight="bold", fontsize=11, color="#d35400", zorder=6)
    ax.text(0, -0.17, "spin", ha="center", va="center", fontsize=7.6, color="#d35400", zorder=6)

    for a0, a1 in [(np.deg2rad(135), np.deg2rad(45)),
                   (np.deg2rad(15), np.deg2rad(-75)),
                   (np.deg2rad(255), np.deg2rad(165))]:
        r = 0.54
        p0 = (r * np.cos(a0), r * np.sin(a0))
        p1 = (r * np.cos(a1), r * np.sin(a1))
        arr = FancyArrowPatch(p0, p1, connectionstyle="arc3,rad=-0.28",
                              arrowstyle="->", mutation_scale=13, color="#d35400", lw=1.7)
        ax.add_patch(arr)
    ax.text(0, -1.42, "Deterministic: $+ \\to | \\to - \\to +$", ha="center", va="bottom",
            fontsize=8.8, color="#a04000", fontweight="bold")

    # Panel C: Unitary 3-Port Splitter + Digital-Twin Readout
    ax = axes[2]
    ax.set_title("(c) Unitary Splitter + Readout\nParallel Exploration $\\to \\mathbb{R}$", pad=8)
    ax.annotate("", xy=(-0.34, 0.0), xytext=(-1.42, 0.0),
                arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=2.4))
    ax.text(-0.92, 0.16, "Input $|\\psi\\rangle$\n(no fixed dest)", ha="center", va="bottom", fontsize=8.4)

    box = FancyBboxPatch((-0.34, -0.34), 0.68, 0.68, boxstyle="round,pad=0.06",
                         fc="#ebf5fb", ec="#1f618d", lw=2.2, zorder=5)
    ax.add_patch(box)
    ax.text(0, 0.05, "$U_0$", ha="center", va="center", fontweight="bold", fontsize=12, color="#1f618d", zorder=6)
    ax.text(0, -0.17, "Tritter", ha="center", va="center", fontsize=7.8, color="#1f618d", zorder=6)

    outs = [(0.78, "+ ($c_+$)", "#27ae60"), (0.0, "| ($c_|$)", "#7d3c98"), (-0.78, "− ($c_-$)", "#c0392b")]
    for oy, lbl, col in outs:
        ax.annotate("", xy=(1.02, oy), xytext=(0.38, oy * 0.35),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2.0))
        ax.text(0.74, oy + (0.15 if oy >= 0 else -0.19), lbl, color=col, fontsize=8.4,
                fontweight="bold", ha="center")

    rbox = FancyBboxPatch((1.05, -0.95), 0.48, 1.90, boxstyle="round,pad=0.05",
                          fc="#f4f6f7", ec="#34495e", lw=1.8, zorder=5)
    ax.add_patch(rbox)
    ax.text(1.29, 0.0, "Readout\n$\\langle\\hat{O}\\rangle$\n$\\in \\mathbb{R}$",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#2c3e50", zorder=6)
    ax.text(0.15, -1.42, "Explores all arms; projects to 1D twin", ha="center", va="bottom",
            fontsize=8.6, color="#1f618d", fontweight="bold")

    fig.suptitle("Physical Mechanisms at the Origin: From Passive 1D Zero to Active Scattering Hub",
                 fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_physics_zerohub_scattering.{ext}"), dpi=300)
    plt.close(fig)

# ==============================================================================
# FIGURE 3: Information-Theoretic Scaling Law + CUSUM Phase Boundary
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    n = np.arange(2, 11)
    p = 0.15
    snr_factor = 1.0 / (1.0 - 2.0 * p)**2
    flat_samples = (2.0**n) * snr_factor * 1.5
    hadamard_samples = n * snr_factor * 3.5

    ax1.semilogy(n, flat_samples, "o-", color="#c0392b", lw=2.3, ms=6,
                 label="Unstructured flat search $\\Omega(2^n / (1-2p)^2)$")
    ax1.semilogy(n, hadamard_samples, "s-", color="#1f618d", lw=2.3, ms=6,
                 label="Orthogonal Walsh–Hadamard / factorized $O(n / (1-2p)^2)$")

    for ni, tag in [(4, "n=4\n(16)"), (6, "n=6\n(64)"), (8, "n=8 (Afa)\n(256 states)")]:
        ax1.axvline(ni, color="#7f8c8d", ls=":", lw=1.0, alpha=0.7)
        y_top = (2.0**ni) * snr_factor * 1.5
        ax1.annotate(tag, xy=(ni, y_top), xytext=(ni - 0.15, y_top * 1.55),
                     ha="center", fontsize=8.3, fontweight="bold", color="#2c3e50")

    ax1.fill_between(n, hadamard_samples, flat_samples, color="#d6eaf8", alpha=0.35)
    ax1.text(6.8, 130, "Exponential\ncompositional\nadvantage", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color="#1b4f72")

    ax1.set_xlim(1.8, 10.2)
    ax1.set_ylim(8, 1.2e4)
    ax1.set_xlabel("Bit Dimension $n$ of Hypercube $\\mathbb{F}_2^n$")
    ax1.set_ylabel("Required Identification Samples (log scale)")
    ax1.set_title("(a) Information-Theoretic Scaling ($p = 0.15$)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94)
    ax1.grid(True, which="both", ls="--", alpha=0.3)

    # Right panel: CUSUM Phase Diagram with completely non-overlapping legend & annotations
    p_grid = np.linspace(0.0, 0.35, 300)
    delta_c = 2.0 * p_grid * (1.0 - p_grid)

    ax2.plot(p_grid, delta_c, color="#1b2631", lw=2.5, label="Critical phase boundary $\\delta_c(p) = 2p(1-p)$")
    ax2.fill_between(p_grid, 0.0, delta_c, color="#fadbd8", alpha=0.75, label="Monitor collapse phase ($\\delta < \\delta_c$)")
    ax2.fill_between(p_grid, delta_c, 0.78, color="#d4efdf", alpha=0.70, label="Stable detection phase ($\\delta > \\delta_c$)")

    p_pts = np.array([0.10, 0.15, 0.20])
    d_pts = 2.0 * p_pts * (1.0 - p_pts) + 0.10
    ax2.scatter(p_pts, d_pts, color="#1e8449", s=85, zorder=6, edgecolor="white", lw=1.3,
                label="Verified PR #1 points (0.00 FA / 300 steps)")

    ax2.scatter([0.15], [0.12], color="#c0392b", marker="X", s=95, zorder=6, edgecolor="white", lw=1.0)
    ax2.annotate("Uncalibrated EMA\n(5.92 FA / 300 steps)", xy=(0.15, 0.12), xytext=(0.20, 0.06),
                 fontsize=8.3, fontweight="bold", color="#922b21",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.2))

    ax2.annotate("Calibrated CUSUM ($H=3.5$)\n0.00 FA, 12.4–17.0 step delay",
                 xy=(0.20, d_pts[2]), xytext=(0.255, 0.55), ha="center",
                 fontsize=8.3, fontweight="bold", color="#145a32",
                 arrowprops=dict(arrowstyle="->", color="#145a32", lw=1.2))

    ax2.set_xlim(0.0, 0.35)
    ax2.set_ylim(0.0, 0.76)
    ax2.set_xlabel("Stationary Observation Noise Rate $p$")
    ax2.set_ylabel("CUSUM Drift Parameter $\\delta$")
    ax2.set_title("(b) CUSUM Conflict-Gate Phase Diagram")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.9)
    ax2.grid(True, ls="--", alpha=0.3)

    fig.suptitle("Scaling Laws and Stability Boundaries for Evidential $\\mathbb{F}_2^n$ Metacognition",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_physics_scaling_phase_boundary.{ext}"), dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Regenerated all 3 polished physics figures.")
