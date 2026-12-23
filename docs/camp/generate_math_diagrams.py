import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Circle

OUT_DIR = "/workspace/ideation_camp_deliverables/math/figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
})

# Colorblind-safe publication palette
NAVY = "#0F172A"
SLATE = "#475569"
BLUE = "#2563EB"
RED = "#DC2626"
TEAL = "#0D9488"
AMBER = "#D97706"
PURPLE = "#7C3AED"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"


def save_both(fig, name):
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    svg_path = os.path.join(OUT_DIR, f"{name}.svg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path} and {svg_path}")


# ============================================================================
# FIGURE 1: 1D Line -> Y-Tripod -> Bifurcation into Z[omega] vs 2-Simplex
# ============================================================================
def make_fig1():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15, 1.15]})
    fig.suptitle(
        "Algebraic Bifurcation of the Three-Ray Pleccative Tripod",
        fontsize=15, fontweight="bold", color=NAVY, y=0.98
    )

    # --- Panel A: 1D Real Line & Naive Y-Tripod ---
    ax = axes[0]
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.35, 1.45)
    ax.axis("off")
    ax.set_title("A. Naive 3-Ray Tripod $\\mathcal{T}_3$\n(Non-Associative)", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)

    # Top inset: 1D real line
    ax.annotate("", xy=(1.2, 1.15), xytext=(-1.2, 1.15),
                arrowprops=dict(arrowstyle="<->", color=SLATE, lw=1.8))
    ax.scatter([0], [1.15], color=NAVY, s=45, zorder=5)
    ax.text(-1.1, 1.26, "$-$", fontsize=12, fontweight="bold", color=RED, ha="center")
    ax.text(0, 1.26, "$0$", fontsize=11, fontweight="bold", color=NAVY, ha="center")
    ax.text(1.1, 1.26, "$+$", fontsize=12, fontweight="bold", color=BLUE, ha="center")
    ax.text(0, 0.96, "1D Real Line ($180^\\circ$, $\\mu_2=\\{\\pm 1\\}$)", fontsize=8.5, color=SLATE, ha="center")

    # Downward arrow to tripod
    ax.annotate("", xy=(0, 0.62), xytext=(0, 0.87),
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.5))

    # Tripod at center (0, -0.15)
    cx, cy = 0.0, 0.08
    R = 0.65
    angles = [np.deg2rad(30), np.deg2rad(150), np.deg2rad(270)]
    labels = ["$+$ (Positive)", "$-$ (Negative)", "$|$ (Pleccative)"]
    colors = [BLUE, RED, TEAL]
    offsets = [(0.18, 0.14), (-0.18, 0.14), (0.48, 0.12)]

    for ang, lab, col, (ox, oy) in zip(angles, labels, colors, offsets):
        ex, ey = cx + R * np.cos(ang), cy + R * np.sin(ang)
        ax.annotate("", xy=(ex, ey), xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2.6))
        ax.text(ex + ox, ey + oy, lab, fontsize=9.5, fontweight="bold", color=col, ha="center", va="center")

    ax.scatter([cx], [cy], color=AMBER, edgecolor=NAVY, s=110, lw=1.5, zorder=6)
    ax.text(cx + 0.24, cy - 0.14, "Hub $0$", fontsize=9, fontweight="bold", color=NAVY)

    # Counterexample box
    box = FancyBboxPatch((-1.35, -1.32), 2.70, 0.34, boxstyle="round,pad=0.05",
                         facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=1.1)
    ax.add_patch(box)
    ax.text(0, -1.15, "$((- ,4)\\oplus_0(3,\\to|))\\oplus_0(5,\\to+) = (+,4)$\n"
                      "$((- ,4)\\oplus_0(5,\\to+))\\oplus_0(3,\\to|) = (|,2)$",
            fontsize=8.2, color="#991B1B", ha="center", va="center")

    # --- Panel B: Path 1 -> Eisenstein Lattice Z[omega] ---
    ax = axes[1]
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("B. Path 1: 3-Way Symmetry ($\\mathbb{Z}[\\omega] \\subset \\mathbb{C}$)\n(Commutative, Associative Ring)", fontsize=11.5, fontweight="bold", color=BLUE, pad=8)

    # Faint Eisenstein lattice points
    w = np.exp(2j * np.pi / 3)
    pts_x, pts_y = [], []
    for a in range(-3, 4):
        for b in range(-3, 4):
            z = 0.55 * (a + b * w)
            if abs(z.real) < 1.45 and abs(z.imag) < 1.25:
                pts_x.append(z.real)
                pts_y.append(z.imag)
    ax.scatter(pts_x, pts_y, color="#CBD5E1", s=22, zorder=1)

    # Unit circle
    circ = Circle((0, 0.18), 0.80, fill=False, linestyle="--", edgecolor="#94A3B8", lw=1.1, zorder=2)
    ax.add_patch(circ)

    # 3 cube roots of unity
    roots = [1 + 0j, w, w**2]
    r_labels = ["$1$", "$\\omega = e^{2\\pi i/3}$", "$\\omega^2 = e^{4\\pi i/3}$"]
    r_cols = [BLUE, TEAL, RED]
    r_offs = [(0.16, 0.08), (-0.12, 0.20), (-0.12, -0.22)]
    for z, lab, col, (ox, oy) in zip(roots, r_labels, r_cols, r_offs):
        ex, ey = 0.80 * z.real, 0.80 * z.imag + 0.18
        ax.annotate("", xy=(ex, ey), xytext=(0, 0.18),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2.5), zorder=4)
        ax.text(ex + ox, ey + oy, lab, fontsize=10, fontweight="bold", color=col, ha="center", va="center")

    # Show vector addition 1 + omega = -omega^2
    s = 0.80 * (1 + w)
    ax.plot([0.80, s.real], [0.18, s.imag + 0.18], linestyle=":", color=PURPLE, lw=1.5)
    ax.plot([0.80 * w.real, s.real], [0.80 * w.imag + 0.18, s.imag + 0.18], linestyle=":", color=PURPLE, lw=1.5)
    ax.annotate("", xy=(s.real, s.imag + 0.18), xytext=(0, 0.18),
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=2.0), zorder=5)
    ax.text(s.real + 0.36, s.imag + 0.30, "$1+\\omega = -\\omega^2$", fontsize=9, fontweight="bold", color=PURPLE, ha="center")
    ax.scatter([0], [0.18], color=NAVY, s=45, zorder=6)

    box_b = FancyBboxPatch((-1.48, -1.40), 2.96, 0.34, boxstyle="round,pad=0.05",
                           facecolor="#EFF6FF", edgecolor="#93C5FD", lw=1.1)
    ax.add_patch(box_b)
    ax.text(0, -1.23, "$1 + \\omega + \\omega^2 = 0$  (Balanced Ternary Phase)\nClosure forces 2D lattice; ideal for $C_3$ cyclic regimes.",
            fontsize=8.3, color="#1E3A8A", ha="center", va="center")

    # --- Panel C: Path 2 -> 2-Simplex Delta^2 (Subjective Logic) ---
    ax = axes[2]
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(-0.38, 1.12)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("C. Path 2: Structured Neutrality ($\\Delta^2$)\n(Pre-Grothendieck $(b, d, u)$ Simplex)", fontsize=11.5, fontweight="bold", color=TEAL, pad=8)

    # Equilateral triangle vertices: D=(0,0), B=(1,0), U=(0.5, sqrt(3)/2)
    h = np.sqrt(3) / 2
    D = np.array([0.0, 0.0])
    B = np.array([1.0, 0.0])
    U = np.array([0.5, h])

    tri = Polygon([D, B, U], closed=True, facecolor="#F0FDFA", edgecolor=NAVY, lw=1.8, zorder=1)
    ax.add_patch(tri)

    # Neutral axis ker(pi): b = d, from U=(0.5, h) down to (0.5, 0)
    ax.plot([0.5, 0.5], [0.0, h], color=TEAL, lw=3.0, linestyle="-", zorder=3)
    ax.scatter([0.5, 0.5], [h, 0.0], color=[AMBER, PURPLE], edgecolor=NAVY, s=75, zorder=5)

    # Vertex labels
    ax.text(-0.04, -0.07, "Disbelief $d=1$\n$(0,1,0)$", fontsize=9, fontweight="bold", color=RED, ha="center", va="top")
    ax.text(1.04, -0.07, "Belief $b=1$\n$(1,0,0)$", fontsize=9, fontweight="bold", color=BLUE, ha="center", va="top")
    ax.text(0.50, h + 0.06, "Vacuous Ignorance\n$u=1$, $(0,0,1)$", fontsize=9, fontweight="bold", color=AMBER, ha="center", va="bottom")

    # Neutral ray annotations
    ax.text(0.54, h * 0.53, "Neutral Ray\n$\\ker(\\pi): b=d$", fontsize=8.8, fontweight="bold", color=TEAL, ha="left", va="center")
    ax.annotate("Max Conflict / Equilibrium\n$(0.5, 0.5, 0)$", xy=(0.5, 0.0), xytext=(0.5, -0.17),
                fontsize=8.3, fontweight="bold", color=PURPLE, ha="center", va="top",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.3))

    # Projection arrow pi(b,d,u) = b - d
    ax.annotate("", xy=(0.95, -0.30), xytext=(0.05, -0.30),
                arrowprops=dict(arrowstyle="<->", color=SLATE, lw=1.4))
    ax.text(0.50, -0.34, "1D Readout Projection: $\\pi(b,d,u) = b - d \\in [-1, 1]$",
            fontsize=8.4, fontweight="bold", color=NAVY, ha="center", va="top")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_both(fig, "fig1_bifurcation_geometry")


# ============================================================================
# FIGURE 2: Indicative Zero (ZeroHub) + Calibrated CUSUM Gate + C3 Steering
# ============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Indicative Zero (ZeroHub) with Calibrated Page CUSUM Hysteresis",
        fontsize=15, fontweight="bold", color=NAVY, y=0.98
    )

    # --- Panel A: State-Flow Diagram of Coupled Semidirect Steering ---
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6.6)
    ax1.axis("off")
    ax1.set_title("A. Coupled Semidirect Operator $\\Phi_{(k, \\phi)}$ on $(m, \\theta, S)$", fontsize=11.5, fontweight="bold", color=NAVY, pad=6)

    def draw_box(ax, x, y, w, h, title, body, fc, ec, tc=NAVY):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.7)
        ax.add_patch(box)
        ax.text(x + w/2, y + h*0.68, title, fontsize=9.8, fontweight="bold", color=tc, ha="center", va="center")
        ax.text(x + w/2, y + h*0.28, body, fontsize=8.4, color=SLATE, ha="center", va="center")

    # Input observation
    draw_box(ax1, 0.3, 4.7, 3.0, 1.35, "1. Evidential Observation",
             "Dempster conflict:\n$K_t = b_{t-1}(1-y_t) + d_{t-1}y_t$", "#EFF6FF", BLUE, "#1E40AF")

    # CUSUM accumulator
    draw_box(ax1, 3.9, 4.7, 3.2, 1.35, "2. Calibrated CUSUM Gate",
             "$S_t = \\max(0, S_{t-1} + K_t - \\delta)$\n$\\delta = 2p(1-p) + \\varepsilon$", "#FFFBEB", AMBER, "#92400E")

    # Decision diamond / hub
    draw_box(ax1, 7.6, 4.7, 2.1, 1.35, "ZeroHub",
             "Threshold Check:\n$S_t \\geq H$ ?", "#FEF2F2", RED, "#991B1B")

    # Steady-state branch (No)
    draw_box(ax1, 0.6, 1.85, 3.9, 1.45, "Steady-State Inertia ($S_t < H$)",
             "Keep phase $\\theta_t = \\theta_{t-1}$\nAccumulate $m_t = \\gamma m_{t-1} + (1 - K_t)$\nZero spurious $C_3$ rotations",
             "#F0FDFA", TEAL, "#115E59")

    # Regime-flip branch (Yes)
    draw_box(ax1, 5.4, 1.85, 4.2, 1.45, "Phase Rotation ($S_t \\geq H$)",
             "Reset inertia $m_t \\leftarrow 0$, $S_t \\leftarrow 0$\nRotate $\\theta_t \\leftarrow \\omega \\cdot \\theta_{t-1}$ ($+120^\\circ$)\nIncrement holonomy $W \\in \\mathbb{Z}_3$",
             "#F5F3FF", PURPLE, "#5B21B6")

    # Bottom theorem summary
    box_bot = FancyBboxPatch((0.6, 0.25), 9.0, 0.95, boxstyle="round,pad=0.10",
                             facecolor=LIGHT_BG, edgecolor="#94A3B8", lw=1.2)
    ax1.add_patch(box_bot)
    ax1.text(5.1, 0.72,
             "Formal Expressiveness (Hamilton-Grassmann Criterion): Magnitude $m$ & phase $\\theta \\in C_3$ are\n"
             "coupled via $S_t$. Closed conflict loops accumulate path holonomy $W \\in \\mathbb{Z}_3$ erased by scalar bandits.",
             fontsize=8.5, color=NAVY, ha="center", va="center")

    # Arrows
    ax1.annotate("", xy=(3.85, 5.38), xytext=(3.35, 5.38), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.8))
    ax1.annotate("", xy=(7.55, 5.38), xytext=(7.15, 5.38), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.8))

    # Branch arrows from ZeroHub
    ax1.annotate("", xy=(2.55, 3.40), xytext=(8.2, 4.65),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.0, connectionstyle="arc3,rad=0.15"))
    ax1.text(4.8, 4.18, "NO ($S_t < H$)", fontsize=8.8, fontweight="bold", color=TEAL, ha="center",
             bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))

    ax1.annotate("", xy=(7.8, 3.40), xytext=(8.7, 4.65),
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=2.0))
    ax1.text(8.95, 4.02, "YES\n($S_t \\geq H$)", fontsize=8.6, fontweight="bold", color=PURPLE, ha="center")

    # --- Panel B: Analytical CUSUM Trajectory Illustration ---
    np.random.seed(42)
    T = 160
    flip_t = 90
    p = 0.15
    delta = 2 * p * (1 - p) + 0.10  # 0.355
    H = 3.5

    K = np.zeros(T)
    S = np.zeros(T)
    for t in range(T):
        if t < flip_t:
            y = 1 if np.random.rand() < (1 - p) else 0
            K[t] = (1 - p) * (1 - y) + p * y
        else:
            y = 1 if np.random.rand() < p else 0
            K[t] = (1 - p) * (1 - y) + p * y
        S[t] = max(0.0, (S[t-1] if t > 0 else 0.0) + K[t] - delta)

    hit = np.where(S >= H)[0][0]
    S_plot = S.copy()
    S_plot[hit+1:] = np.nan

    ax2.plot(np.arange(T), S_plot, color=BLUE, lw=2.3, label="CUSUM $S_t$ ($\\delta = 2p(1-p)+0.10$)")
    ax2.axhline(H, color=RED, linestyle="--", lw=1.8, label=f"Threshold $H = {H}$ (0.00 false alarms)")
    ax2.axvline(flip_t, color=AMBER, linestyle=":", lw=2.0, label=f"Silent Regime Flip ($t={flip_t}$)")
    ax2.scatter([hit], [S[hit]], color=PURPLE, s=90, zorder=6, edgecolor=NAVY)

    ax2.axvspan(0, flip_t, color="#F0FDFA", alpha=0.55, zorder=0)
    ax2.axvspan(flip_t, T, color="#FEF2F2", alpha=0.45, zorder=0)

    ax2.annotate(f"ZeroHub Trigger\n(delay = {hit - flip_t} steps)",
                 xy=(hit, S[hit]), xytext=(hit + 12, H + 0.35),
                 fontsize=8.8, fontweight="bold", color=PURPLE,
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.6))

    ax2.text(44, 2.2, "Stationary Regime\n$\\mathbb{E}[K_t] = 2p(1-p) < \\delta$\nNegative drift $\\Rightarrow \\mathrm{ARL}_0 \\geq e^{\\lambda^* H}$",
             fontsize=8.5, color="#115E59", ha="center",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=TEAL, alpha=0.9))

    ax2.text(127, 1.0, "Post-Flip\n$\\mathbb{E}[K_t] = 1 - 2p(1-p) > \\delta$\nPositive drift $\\Rightarrow \\mathcal{O}(H/\\mu_1)$",
             fontsize=8.5, color="#991B1B", ha="center",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=RED, alpha=0.9))

    ax2.set_title("B. Stationary Noise Suppression vs. Fast Flip Detection", fontsize=11.5, fontweight="bold", color=NAVY, pad=6)
    ax2.set_xlabel("Time Step $t$", fontsize=10, color=NAVY)
    ax2.set_ylabel("CUSUM Conflict Statistic $S_t$", fontsize=10, color=NAVY)
    ax2.set_xlim(0, T)
    ax2.set_ylim(-0.2, 4.6)
    ax2.grid(True, color=GRID, linestyle="-", linewidth=0.7)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_both(fig, "fig2_zerohub_cusum_routing")


# ============================================================================
# FIGURE 3: Two-Layer Neurosymbolic Digital Twin Architecture (F2^4 x F2^4 -> R)
# ============================================================================
def make_fig3():
    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(7.25, 6.45, "Two-Layer Neurosymbolic Digital Twin: Cyclic $\\mathbb{F}_2^n$ Exploration & 1D Readout",
            fontsize=14.5, fontweight="bold", color=NAVY, ha="center", va="center")

    # --- Upstairs Layer Container ---
    up = FancyBboxPatch((0.4, 3.35), 13.7, 2.65, boxstyle="round,pad=0.15",
                        facecolor="#F8FAFC", edgecolor=BLUE, lw=2.0)
    ax.add_patch(up)
    ax.text(0.7, 5.75, "UPSTAIRS: Bounded Cyclic Symbolic Exploration (Igbo Afa Algebra $G = \\mathbb{F}_2^4 \\times \\mathbb{F}_2^4$, $256$ States)",
            fontsize=10.5, fontweight="bold", color=BLUE, ha="left", va="center")

    def card(x, y, w, h, title, body, fc, ec, tc):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10", facecolor=fc, edgecolor=ec, lw=1.6)
        ax.add_patch(b)
        ax.text(x + w/2, y + h*0.72, title, fontsize=9.6, fontweight="bold", color=tc, ha="center", va="center")
        ax.text(x + w/2, y + h*0.30, body, fontsize=8.4, color=SLATE, ha="center", va="center")

    card(0.75, 3.65, 3.7, 1.75, "1. Evidential Memory $\\Delta^2$",
         "Each rule $x \\in \\mathbb{F}_2^n$ stores $(b,d,u)$\nDecayed evidence $\\gamma < 1$\nSeparates ignorance $u$ from conflict $K$",
         "#EFF6FF", BLUE, "#1E40AF")

    card(5.15, 3.65, 4.1, 1.75, "2. Afa / Walsh-Hadamard Probes",
         "Self-inversed group $x \\oplus x = 0$\nHierarchical $\\mathbb{F}_2^4 \\times \\mathbb{F}_2^4$ registers\n$2\\times$ per-bit SNR: $\\Delta p_4 = (1-2p)/4$",
         "#F5F3FF", PURPLE, "#5B21B6")

    card(9.95, 3.65, 3.8, 1.75, "3. CUSUM Conflict Gate",
         "Monitors $K_t$ vs. floor $2p(1-p)$\n$H = 3.5 \\Rightarrow 0.00$ false alarms\nTriggers RLS reset & XOR jump",
         "#FFFBEB", AMBER, "#92400E")

    # Arrows upstairs
    ax.annotate("", xy=(5.10, 4.52), xytext=(4.50, 4.52), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.8))
    ax.annotate("", xy=(9.90, 4.52), xytext=(9.30, 4.52), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.8))

    # --- Projection Bridge ---
    ax.annotate("", xy=(4.2, 2.30), xytext=(4.2, 3.30),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.8))
    ax.text(4.45, 2.82, "Readout Projection\n$\\pi(b,d,u) = b - d \\in [-1, 1]$",
            fontsize=9.2, fontweight="bold", color=TEAL, ha="left", va="center")

    ax.annotate("", xy=(10.5, 3.30), xytext=(10.5, 2.30),
                arrowprops=dict(arrowstyle="->", color=RED, lw=2.8))
    ax.text(10.75, 2.82, "Noisy Feedback\n$y_t \\in \\{0, 1\\}$ (noise $p$)",
            fontsize=9.2, fontweight="bold", color=RED, ha="left", va="center")

    # --- Downstairs Layer Container ---
    down = FancyBboxPatch((0.4, 0.35), 13.7, 1.85, boxstyle="round,pad=0.15",
                          facecolor="#F0FDFA", edgecolor=TEAL, lw=2.0)
    ax.add_patch(down)
    ax.text(0.7, 1.92, "DOWNSTAIRS: 1D Classical Real-Line Execution & Digital Twin Telemetry ($\\mathbb{R}$)",
            fontsize=10.5, fontweight="bold", color="#115E59", ha="left", va="center")

    # 1D axis inside downstairs
    ax.annotate("", xy=(12.8, 1.05), xytext=(1.4, 1.05),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=2.0))
    ax.scatter([2.2, 7.1, 11.8], [1.05, 1.05, 1.05], color=[RED, AMBER, BLUE], s=85, zorder=5, edgecolor=NAVY)
    ax.text(2.2, 0.65, "$-1$ (Reject / Disbelief)", fontsize=8.8, fontweight="bold", color=RED, ha="center")
    ax.text(7.1, 0.65, "$0$ (Projected Neutrality $\\ker(\\pi)$)", fontsize=8.8, fontweight="bold", color="#92400E", ha="center")
    ax.text(11.8, 0.65, "$+1$ (Commit / Belief)", fontsize=8.8, fontweight="bold", color=BLUE, ha="center")
    ax.text(7.1, 1.42, "Scalar action selection, regret accounting, and physical/digital-twin actuation",
            fontsize=8.8, color=SLATE, ha="center")

    plt.tight_layout()
    save_both(fig, "fig3_two_layer_afa_architecture")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("All 3 publication-grade figures generated successfully.")
