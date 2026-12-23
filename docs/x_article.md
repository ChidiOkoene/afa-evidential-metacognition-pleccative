# Scalar Zero Collapses. Conflict-Gated Metacognition Doesn't.

**Thesis.** Compress ternary epistemic state onto one real number and you inherit a **three-way collapse at zero**: absence, conflict, and openness become indistinguishable. Under silent regime change that shows up as perseveration, late recovery, and monitor collapse. We replace scalar annihilation with Subjective Logic \((b,d,u)+K\), calibrated CUSUM, compositional \(\mathbb{F}_2^n\) exploration, and—only when path matters—coupled \(\mathbb{R}_{\ge 0}\rtimes C_3\) holonomy.

**Code:** [github.com/ChidiOkoene/afa-evidential-metacognition-pleccative](https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative)

---

## 1. The bug (before the lore)

On the line: \(-4+8=+4\). Always.  
After a silent flip, a 1D agent either sticks or thrash-fires. Ambiguous \(50/50\) decoys look like “weak belief.”

Snap-Y three-ray arithmetic fails associativity (executable in-repo):

\[
(-3+5)+|4 \;\neq\; -3+(5+|4).
\]

So the viral “pleccative” meme is a **diagnostic**, not a drop-in algebra.

![Geometry lift](../figures/fig1_geometry_lift.png)

![Bifurcation (camp)](../figures/camp/fig1_bifurcation_geometry.png)

---

## 2. Architecture in one screen

![Loop](../figures/fig2_architecture_loop.png)

![Camp architecture](../figures/camp/fig3_two_layer_afa_architecture.png)

**Observations → \(K\) → CUSUM / ZeroHub → (ω-rotate | \(O(n)\) re-explore) → 1D act**

- **Upstairs:** Walsh–Hadamard / hierarchical \(\mathbb{F}_2^4\times\mathbb{F}_2^4\) (*Afa*-inspired)  
- **Mezzanine:** \(\delta=2p(1-p)+\mathrm{margin}\); at \(H=3.5\), **FA = 0.00 / 300** for \(p\in\{0.10,0.15,0.20\}\)  
- **Downstairs:** \(\pi(b,d,u)=b-d\)

![CUSUM phase](../figures/fig3_cusum_phase.png)

![Physics phase boundary](../figures/camp/fig_physics_scaling_phase_boundary.png)

---

## 3. Verified v4 punchlines

Reproduce: `python -m benchmarks.run_all`

**CUSUM-gated μ₃ on cyclic \(C_3\) (80 seeds):** **91.81%** opt acc vs ε-Greedy **82.51%**, triggers **32.6 → 5.3**, recovery **6.5** steps. Ungated EMA μ₃ previously trailed (**76.35%**)—gating closes the tax.

**Coupled \(\mathbb{R}_{\ge 0}\rtimes C_3\) hysteretic loop (60 seeds):** **69.21%** acc, recovery **3.1** steps, mean \(|w|=\mathbf{323}\) (baselines: winding **0**).

**\(n=8\) long horizon:** per-bit Hamming **64.32%**, exact-match **8.69%** (~3× flat **2.82%**)—SNR-limited, **not solved**.

**Honest nulls (claim audit):** flat \(n=4\) exact-match still leads (**50.56%** vs V4 **30.55%**); v1/v2 flat XOR ≈ Uniform / Rand Perm (ties, not wins).

![v4 scaling](../figures/fig4_v4_scaling.png)

![C₃ + hysteresis](../figures/fig5_c3_and_hysteresis.png)

| Suite | Headline |
|-------|----------|
| v1 | Evidential+\(K\) cuts ambig/persev; XOR ≈ Uniform (`68.62` vs `68.87`) |
| v2 | XOR ≈ Rand Perm; EMA FA `5.92/300` |
| v3 | Residual RLS scaling + CUSUM phase (`H=3.5` → FA `0.00`) |
| v4 | WH / gated μ₃ / Coupled holonomy (numbers above) |

---

## 4. Why history keeps rediscovering triads (short)

Hamilton/Grassmann: opposition ≠ cancellation. Peirce’s Thirdness, Igbo *Ezumezu*, *Afa*’s `16×16`, Syādvāda’s conditional truth—all refuse dyadic annihilation. We operationalize that as upstairs combinatorial exploration + downstairs 1D twin—not as ethnography.

Bare `(arm, mag, dest)` is sugar until coupling; the hysteretic benchmark is the litmus.

---

## 5. What we want from you

- Counterexamples to ZeroHub routing  
- Cleaner maps \((b,d,u)\to\mu_3\)  
- Non-Bernoulli drifts for \(K_t\)  
- Real stacks that log `ZeroHub.traces`

**Repo:** https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative  
**Paper:** `paper/main.tex` · figures in `figures/` and `figures/camp/`

*Chidiebere Okoene · MIT*
