# Scalar Zero Collapses. Conflict-Gated Metacognition Doesn't.

**Thesis.** Compress ternary epistemic state onto one real number and you inherit a **three-way collapse at zero**: absence, conflict, and openness become indistinguishable. Under silent regime change that shows up as perseveration, late recovery, and monitor collapse. We replace scalar annihilation with Subjective Logic (b, d, u) + K, calibrated CUSUM, Walsh–Hadamard probes over 𝔽₂ⁿ (*Afa*-inspired), and—only when path matters—coupled ℝ≥₀ ⋊ C₃ holonomy.

**Code:** [github.com/ChidiOkoene/afa-evidential-metacognition-pleccative](https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative)

---

## 1. The bug (before the lore)

On the line: −4 + 8 = +4. Always.  
After a silent flip, a 1D agent either sticks or thrash-fires. Ambiguous 50/50 decoys look like “weak belief.”

Snap-Y three-ray arithmetic fails associativity (executable in-repo):

(−3 + 5) + |4 ≠ −3 + (5 + |4).

So the viral “pleccative” meme is a **diagnostic**, not a drop-in algebra.

![Geometry lift: scalar collapse → Y-tripod → μ₃ / (b, d, u)](../figures/fig1_geometry_lift.png)

---

## 2. Architecture in one screen

**Observations → K → CUSUM / ZeroHub → (ω-rotate | O(n) re-explore) → 1D act**

- **Upstairs:** Walsh–Hadamard probes over 𝔽₂ⁿ (*Afa*-inspired)  
- **Mezzanine:** δ = 2p(1 − p) + 0.10; at H = 3.5, **FA = 0.00 / 300** for p ∈ {0.10, 0.15, 0.20}  
- **Downstairs:** π(b, d, u) = b − d  

![Two-layer Afa / CUSUM digital twin](../figures/camp/fig3_two_layer_afa_architecture.png)

The calibrated CUSUM phase diagram (FA vs detection delay) lives in the Medium deep-dive and the arXiv draft; the punchline here is the **0.00** false-alarm band at H = 3.5.

---

## 3. Verified v4 punchlines

Reproduce: `python -m benchmarks.run_all`

**CUSUM-gated μ₃ on cyclic C₃ (80 seeds):** **91.81%** opt acc vs ε-Greedy **82.51%**, triggers **32.6 → 5.3**, recovery **6.5** steps. Ungated EMA μ₃ previously trailed (**76.35%**)—gating closes the tax.

**Coupled ℝ≥₀ ⋊ C₃ hysteretic loop (60 seeds):** **69.21%** acc, recovery **3.1** steps, mean |w| = **323** (baselines: winding **0**).

**n = 8 long horizon (Walsh–Hadamard over 𝔽₂ⁿ):** per-bit Hamming **64.32%**, exact-match **8.69%** (~3× flat **2.82%**)—SNR-limited, **not solved**. Hierarchical 𝔽₂⁴ × 𝔽₂⁴ under scalar feedback trails (2.32% / 4.44% exact)—register SNR doubling needs separate (r_L, r_R).

**Honest nulls (claim audit):** flat n = 4 exact-match still leads (**50.56%** vs V4 **30.55%**); v1/v2 flat XOR ≈ Uniform / Rand Perm (ties, not wins).

![C₃ gated μ₃ and hysteretic Coupled recovery](../figures/fig5_c3_and_hysteresis.png)

| Suite | Headline |
|-------|----------|
| v1 | Evidential+K cuts ambig/persev; XOR ≈ Uniform (`68.62` vs `68.87`) |
| v2 | XOR ≈ Rand Perm; EMA FA `5.92/300` |
| v3 | Residual RLS scaling + CUSUM phase (H = 3.5 → FA `0.00`) |
| v4 | WH over 𝔽₂ⁿ / gated μ₃ / Coupled holonomy (numbers above) |

---

## 4. Why history keeps rediscovering triads (short)

Hamilton/Grassmann: opposition ≠ cancellation. Peirce’s Thirdness, Igbo *Ezumezu*, *Afa*’s 16×16, Syādvāda’s conditional truth—all refuse dyadic annihilation. We operationalize that as upstairs combinatorial exploration + downstairs 1D twin—not as ethnography.

Bare (arm, mag, dest) is sugar until coupling; the hysteretic benchmark is the litmus.

---

## 5. What we want from you

- Counterexamples to ZeroHub routing  
- Cleaner maps (b, d, u) → μ₃  
- Non-Bernoulli drifts for K_t  
- Real stacks that log `ZeroHub.traces`

**Repo:** https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative  
**Paper:** `paper/main.tex` · more figures in `docs/medium_article.md` and `figures/camp/`

*Chidiebere Okoene · MIT*
