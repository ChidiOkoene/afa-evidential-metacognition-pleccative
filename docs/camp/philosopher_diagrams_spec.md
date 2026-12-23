# Conceptual Diagram Specifications (Philosopher)

## Diagram 1: The Three-Way Collapse of Scalar `0` vs. the `(b, d, u)` Simplex + Conflict Gate
- **Left Panel (1D Binary Line $\mathbb{R}$):**
  - Horizontal axis from `-` (Disbelief) to `+` (Belief) with a single point `0` in the center.
  - Three distinct callout arrows all colliding into the single dot `0`:
    1. *Absence* (No evidence yet / unseen state)
    2. *Dynamic Equilibrium* (Opposing evidence canceling: 50/50 decoy OR silent regime flip)
    3. *Epistemic Openness* (Unmapped / rule-sparse domain)
  - Caption: *"Scalar `0` erases why net evidence is zero, forcing perseveration or blind noise."*
- **Right Panel (2D Evidential Simplex $\Delta^2$ + Conflict `K`):**
  - Equilateral $120^\circ$ triangle with vertices `b` (Belief / `+`), `d` (Disbelief / `-`), and `u` (Uncertainty / Epistemic Openness).
  - Top vertex `(0, 0, 1)` = Pure Absence (`u = 1`).
  - Bottom midpoint `(0.5, 0.5, 0)` = Dynamic Equilibrium; split by orthogonal **Dempster Conflict `K` + CUSUM Gate**:
    - Low `K` -> Stationary 50/50 decoy (avoid / do not over-switch)
    - High `K > H` -> Silent regime flip (trigger `ZeroHub` routing into cyclical exploration)

## Diagram 2: The Two-Layer `ars inveniendi` / `ars iudicandi` Neurosymbolic Loop
- **Upstairs Layer (`ars inveniendi` — Cyclical Discovery Space):**
  - Finite combinatorial state space ($\mathbb{F}_2^n$ *Afa*-style bit-factorized XOR / Walsh-Hadamard probes, or $C_3$ $\mu_3$ phase states).
  - Properties labeled: *Bounded, Cyclical, Non-circular (no pre-declared destination), Compositional.*
- **Middle Gate (`ZeroHub` — Indicative Zero & Calibrated CUSUM):**
  - Evaluates `(b, d, u)` and conflict `K_t`.
  - If `S_t > H` (unexpected conflict) or high `u` -> routes upstairs for structured exploration.
  - If stable and low `u` -> compiles invariant and projects downstairs.
- **Downstairs Layer (`ars iudicandi` — 1D Digital-Twin Execution on $\mathbb{R}$):**
  - Readout projection $\pi(b, d, u) = b - d \in \mathbb{R}$.
  - Properties labeled: *Fast scalar execution, physical actuation, accounting.*
  - Feedback arrow returning live environment outcomes back into `ZeroHub` / `(b, d, u)`.
