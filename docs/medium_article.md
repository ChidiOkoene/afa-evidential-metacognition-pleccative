# When Zero Is Not Zero: Unbundling Scalar Collapse with Conflict-Gated Metacognition

*A technical deep-dive on the three-way collapse of scalar `0`, calibrated CUSUM, compositional 𝔽₂ⁿ exploration, and what four benchmark generations actually proved—including the honest nulls.*

**Repository:** [github.com/ChidiOkoene/afa-evidential-metacognition-pleccative](https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative)

![Geometric lift: scalar collapse → Y-tripod → μ₃ / (b, d, u)](../figures/fig1_geometry_lift.png)

---

## The concrete failure first

Your agent’s metacognitive layer still does −4 + 8 = +4 on a line.

That is not a cute algebra joke—it is a **deployment bug**. Compress belief onto one signed real and three distinct states smash into the same annihilator:

1. **Absence** — no evidence yet  
2. **Conflict** — strong for *and* against (silent flip, 50/50 decoy)  
3. **Openness** — the current binary predicate does not apply; explore  

After a silent rule flip, a 1D agent either **perseverates** (UCB1) or treats every noisy disagreement as a flip (**monitor collapse**). Ambiguous traps waste pulls because “uncertain” and “contradictory” look identical at `0`.

![Bifurcation geometry (camp)](../figures/camp/fig1_bifurcation_geometry.png)

---

## The meme as diagnostic (not the product)

In December 2026 a viral “pleccative numbers” intuition—adjoining a third ray `|n` at 120°—diagnosed why the 180° line feels cramped. Literal 1D three-ray arithmetic is **not** a free lunch. Executable counterexample (in `tests/test_pleccative_algebra.py`):

(−3 + 5) + |4 ≠ −3 + (5 + |4).

Tagging every term with a pre-declared destination also begs the exploratory question. The productive move is **architectural**, not “a new number system.”

---

## Physics in one screen: why “neutral” is not a third sign

In physics, neutrality never sits as a third stiff wire on the same 1D line as `+` and `−`. It shows up as a **gauge reference** (circuit neutral) or a **zero-charge subspace** (neutron ≠ photon ≠ dipole). Real 120° symmetry *does* exist—3-phase AC, SU(3) color, soap-film triple junctions—but it stabilizes in **2D** as three energy valleys around a triple point, never as three 1D rays.

Once you add a third branch, `0` becomes a **scattering junction** (circulator / unitary splitter), not a passive origin. That is exactly the ZeroHub intuition: route, rotate, or explore—do not annihilate.

![Landau potential landscape](../figures/camp/fig_physics_potential_landscape.png)

Those three basins are the physical dual of μ₃ polarity. Pair them with the ZeroHub scattering picture: once a third branch exists, `0` routes rather than annihilates.

![ZeroHub as a scattering junction](../figures/camp/fig_physics_zerohub_scattering.png)

The operational twin is the conflict gate below: set δ above the stationary disagreement rate and false alarms collapse.

![CUSUM phase boundary δ_c = 2p(1 − p)](../figures/camp/fig_physics_scaling_phase_boundary.png)

---

## Two legitimate lifts (and one expressiveness litmus)

| Structure | What it fixes | Zero behavior |
|-----------|---------------|---------------|
| **μ₃** Eisenstein a + bω + cω², ω = e^(i2π/3) | Closed associative ring; ω-rotation | Cyclotomic identity 1 + ω + ω² = 0 |
| **(b, d, u)** simplex + Dempster K | Uncertainty as a barycentric coordinate; conflict first-class | Hub of a triangle, not a line |
| **Coupled ℝ≥₀ ⋊ C₃** | Path-dependent holonomy | Nonzero winding on hysteretic loops |

Bare (arm, mag, dest) inspected externally at `0` is a **direct product**—syntactic sugar—until coupling is demonstrated. Hamilton’s expressiveness litmus: quaternions mattered because multiplication *coupled* scalar and vector. We test that litmus on `HystereticLoopEnv`.

---

## Cross-cultural lineage (after the engineering hook)

Once the failure mode is clear, the intellectual genealogy becomes useful rather than ornamental:

- **Hamilton / Grassmann** — opposition is not cancellation; rotation needs non-commutative structure.  
- **Peirce’s Thirdness** — dyads are unstable without a mediating habit/rule.  
- **Igbo *Ezumezu*** (Chimakonam) — complementary third value; poles harmonize without annihilating.  
- **Igbo *Afa*** / *Ifá* / *Yijing* / Llull — finite combinatorial engines for exploration without pre-declaring the endpoint (16×16 = 256).  
- **Syādvāda** — conditional truth maps cleanly onto intentional `dest='?'`.

This is **structural homage**, not ethnography. The code borrows finite algebras and relational thirdness; it does not claim to encode ritual practice.

---

## The neurosymbolic twin (three storeys)

![Empirical architecture loop](../figures/fig2_architecture_loop.png)

The upstairs / ZeroHub / downstairs split is the same story as the camp diagram below—kept here so the empirical loop and the conceptual twin can be compared side by side with prose between them.

![Camp: two-layer Afa / CUSUM digital twin](../figures/camp/fig3_two_layer_afa_architecture.png)

The mezzanine is not a passive origin—it is a scattering hub. Conflict mass K feeds a calibrated CUSUM that decides when to rotate, reset, or keep walking.

![Camp: ZeroHub + CUSUM routing](../figures/camp/fig2_zerohub_cusum_routing.png)

**Downstairs:** 1D readout π(b, d, u) = b − d (or E = b + a u) for execution.  

**Mezzanine:** Dempster conflict K into **calibrated CUSUM**

S_t = max(0, S_(t−1) + K_t − δ), with δ = 2p(1 − p) + margin.

Under stationary noise p, disagreements arrive at rate 2p(1 − p). Drift **below** that floor → monitor collapse; drift **above** → restoring force. At H = 3.5, false alarms are **`0.00` / 300 steps** for p ∈ {0.10, 0.15, 0.20} with flip detection still in the **12–17** step band.

**Upstairs:** Walsh–Hadamard probes over 𝔽₂ⁿ (*Afa*-inspired), residual RLS, optional hierarchical 𝔽₂⁴ × 𝔽₂⁴ chunking at n = 8 (register SNR doubling only with separate (r_L, r_R)), hard covariance reset on CUSUM fire.

---

## What broke in v1–v3 (credibility lock)

### v1 — flat 16-arm bandit

Unbundling into (b, d, u) + K cuts ambiguous-trap waste and perseveration versus UCB1. Flat 𝔽₂⁴ XOR **ties** Uniform on accuracy (`68.62%` vs `68.87%`)—we do **not** claim an algebraic win here.

| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|-------------:|----------:|------------:|
| 1D ε-Greedy | 60.34 | 42.4 | 30.0 | 98.1 |
| 1D UCB1 | 50.76 | 60.3 | 84.4 | 100.5 |
| Discounted TS (Bayesian) | 41.68 | 71.7 | 55.9 | 82.5 |
| Evidential+K (Uniform Ablation) | 68.87 | 26.9 | 20.4 | 56.2 |
| Evidential+K + Afa 𝔽₂⁴ XOR | 68.62 | 25.2 | 19.4 | 56.4 |

### v2 — structured Hamming flips

XOR ≈ Rand Perm again (`47.42%` vs `46.80%` on structured flips). Stationary EMA false alarms: **5.92 / 300**; stationary opt acc **65.29%**.

| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|-------------:|----------:|------------:|
| 1D ε-Greedy (structured) | 36.94 | 71.4 | 18.2 | 56.0 |
| Sliding-Window UCB (W=50) | 22.22 | 70.6 | 11.4 | 73.5 |
| Tuned Discounted TS (γ=0.98) | 22.44 | 104.0 | 21.7 | 70.0 |
| Evidential+K + Rand Perm | 46.80 | 51.0 | 14.9 | 50.2 |
| Evidential+K + Afa 𝔽₂⁴ XOR | 47.42 | 51.5 | 15.5 | 50.6 |

### v3 — scaling + CUSUM phase diagram

Credit-assignment bug: rewarding all n bits on `+1` reinforced wrong bits. Fix: residual RLS + Hamming-ball-1 + XOR probes. Early crossover at n = 8 (`5.81%` vs flat `2.47%`) is **not** “n = 8 solved.”

| n | States | Flat Acc % | Bit Acc % | Flat Rec | Bit Rec | DTS % | SW-UCB % |
|--:|-------:|-----------:|----------:|---------:|--------:|------:|---------:|
| 4 | 16 | 58.69 | 25.83 | 50.5 | 93.1 | 12.40 | 18.93 |
| 6 | 64 | 11.86 | 12.68 | 130.1 | 107.5 | 2.13 | 1.51 |
| 8 | 256 | 2.47 | 5.81 | 196.0 | 164.3 | 0.36 | 0.40 |

![CUSUM FA / detection-delay phase diagram](../figures/fig3_cusum_phase.png)

Pre-gating cyclic baseline (audit continuity): μ₃+ZeroHub recovered in **4.2** steps with perseveration **16.6**, but trailed ε-Greedy accuracy (**76.31%** vs **83.54%**)—the stability–flexibility tax.

---

## v4 breakthroughs (verified)

Three upgrades: Walsh–Hadamard probes over 𝔽₂ⁿ for thin SNR; **CUSUM-gate** ω-rotation; Coupled ℝ≥₀ ⋊ C₃ holonomy litmus.

### Scaling (40 seeds)

| Horizon | n | V4 Bit % | V4 Exact % | Flat Exact % | Notes |
|---------|--:|---------:|-----------:|-------------:|-------|
| Standard max(150, 25n) | 4 | 69.14 | 30.55 | **50.56** | Flat still wins exact-match |
| Standard | 8 | 62.63 | 3.94 | 3.71 | Exact-match SNR-limited |
| Long T_flip = 400 | 8 | **64.32** | **8.69** | 2.82 | ~3× exact vs flat; per-bit holds |

Exact-match SNR ceiling: under independence, p_exact ≈ p_bit⁸ gives 0.643⁸ ≈ 2.9%; bit correlation lifts the empirical exact-match to **8.69%**. Hierarchical 𝔽₂⁴ × 𝔽₂⁴: exact **2.32%** / **4.44%** (std / long)—register factoring doubles per-bit SNR *iff* the env returns separate (r_L, r_R); under a single scalar reward, full-rank Walsh–Hadamard wins.

![v4 scaling curves](../figures/fig4_v4_scaling.png)

### CUSUM-gated μ₃ on cyclic C₃ (80 seeds)

| Agent | Opt Acc % | Recovery | Persev | Triggers |
|-------|----------:|---------:|-------:|---------:|
| 1D ε-Greedy | 82.51 | 10.7 | 30.6 | 0.0 |
| 1D UCB1 | 72.55 | 29.2 | 90.2 | 0.0 |
| Discounted TS | 75.40 | 20.8 | 66.5 | 0.0 |
| Evidential (b, d, u) + C₃ Afa | 82.71 | 16.3 | 51.8 | 30.1 |
| μ₃ + Indicative-Zero (EMA) | 76.35 | 4.3 | 18.4 | 32.7 |
| **μ₃ + ZeroHub + CUSUM gate** | **91.81** | **6.5** | 34.1 | **5.3** |

Gating closes the accuracy gap while cutting triggers **32.7 → 5.3**.

### Hysteretic holonomy (60 seeds)

| Agent | Opt Acc % | Recovery | mean &#124;w&#124; |
|-------|----------:|---------:|--------------------:|
| 1D ε-Greedy | 68.82 | 5.3 | 0.0 |
| 1D UCB1 | 66.83 | 14.7 | 0.0 |
| Passive (state, tag) | 67.00 | 6.0 | 0.0 |
| **Coupled ℝ≥₀ ⋊ C₃** | **69.21** | **3.1** | **323.0** |

Only the coupled agent carries nonzero holonomy—and it leads recovery.

![C₃ and hysteresis](../figures/fig5_c3_and_hysteresis.png)

---

## Cognitive parallel (why humans already refuse scalar zero)

Evaluative space separates indifference from ambivalence; BIS / Nelson–Narens monitoring gate unexpected uncertainty; Yu & Dayan formalize expected vs unexpected uncertainty; WCST and dopaminergic flexibility (Cools & D’Esposito) encode the same stability–flexibility tax our ungated μ₃ paid. Moore’s structured randomization and event-file binding (Hommel; Cisek) motivate when binding intention locally becomes *formally* expressive—exactly the hysteretic case.

---

## Try it yourself

```bash
pip install -e ".[dev]"
pytest
python -m benchmarks.run_all
```

Figures: `figures/` and `figures/camp/`. Tables: `results/`. Paper: `paper/main.tex`.

---

## Limitations (because hype kills science)

- Bandit-scale simulators, not a shipped LLM stack.  
- Igbo / Jain / Peircean references are **structural**, not anthropological claims.  
- Flat n = 4 still beats Walsh–Hadamard on exact-match (`50.56%` vs `30.55%`).  
- At n = 8, exact-match remains SNR-limited (`3.94%` std / `8.69%` long); Δp = (1 − 2p)/n is thin, and p_exact ≈ p_bit⁸ (0.643⁸ ≈ 2.9%) is the independence floor that correlation only partially lifts.  
- Ungated μ₃ does **not** dominate ε-Greedy until CUSUM gating.  
- Bare tagged tuples are not a new algebra until coupling is shown.

---

## Open problems

1. Cleaner morphisms (b, d, u) → μ₃ that preserve conflict geometry.  
2. Non-Bernoulli drifts for K_t under heavy-tailed observation noise.  
3. Hostile counterexamples to ZeroHub routing / snap-Y axiom suites.

**Repo:** [github.com/ChidiOkoene/afa-evidential-metacognition-pleccative](https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative)

*Chidiebere Okoene · bibliography keys match `paper/refs.bib`.*
