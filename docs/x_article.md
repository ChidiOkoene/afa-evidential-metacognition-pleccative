# Scalar Zero Collapses; Pleccative Arithmetic Doesn't

**Thesis.** Neurosymbolic agents that compress ternary epistemic state to one real number inherit a **three-way collapse at zero**: \(+\), \(-\), and \(|/\text{uncertainty}\) become indistinguishable near \(0\). Under silent regime change, that collapse shows up as **perseveration**, **late recovery**, and **over-confident flips**. This repo replaces scalar cancellation with:

- **Indicative Zero** (`ZeroHub`) — route overshoot by intentional `dest`, not annihilation  
- **μ₃** Eisenstein phasors — associative \(C_3\) rotation  
- **\((b,d,u)\)** Subjective Logic + Dempster \(K\) — conflict as a first-class signal  
- **Calibrated CUSUM** — \(\delta = 2p(1-p) + \mathrm{margin}\) on \(K_t\)  
- **\(\mathbb{F}_2^n\) Igbo *Afa*** explorer — XOR + Walsh–Hadamard when SNR is thin  

**Code:** [github.com/ChidiOkoene/afa-evidential-metacognition-pleccative](https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative)

---

## 1. The motivating bug

On the line: \(-4 + 8 = +4\). Always.  
On the Y with open intention: crossing zero can **branch** (`dest='?'`) instead of committing.

Snap-Y arithmetic is **non-associative** (executable counterexample in `tests/test_pleccative_algebra.py`):

\[
(-3+5)+|4 \neq -3+(5+|4).
\]

So “fixing” triads with vector snap is not a ring—it’s a quantization hazard.

![Geometry lift](../figures/fig1_geometry_lift.png)

---

## 2. Two serious lifts

| Object | Role |
|--------|------|
| \(\mu_3 \in \mathbb{Z}[\omega]\), \(\omega=e^{i2\pi/3}\) | Exact ring; \(\omega\)-multiply = 120° phase step |
| \((b,d,u)\), \(b+d+u=1\) | Evidential simplex; \(K\) from Dempster combination |

**CoupledPleccative** (\(\mathbb{R}_{\geq 0} \rtimes C_3\) + winding) is the hysteresis litmus: memoryless \(\mu_3\) is not enough when path matters.

---

## 3. Architecture (one screen)

![Loop](../figures/fig2_architecture_loop.png)

**Observations → \(K\) → CUSUM/ZeroHub → (ω-rotate | O(n) re-explore) → 1D act**

Upstairs: bit-factorized RLS, Walsh–Hadamard at \(n=8\).  
Mezzanine: Page-style CUSUM with drift tied to stationary Bernoulli conflict floor.

![CUSUM phase](../figures/fig3_cusum_phase.png)

---

## 4. Benchmarks (placeholders for v4 numbers)

Reproduce: `python -m benchmarks.run_all`

| Suite | Question |
|-------|----------|
| v1 | Flat 16-arm non-stationary bandit |
| v2 | Hamming-structured flips vs uniform |
| v3 | Scaling \(n\in\{4,6,8\}\) + CUSUM calibration |
| v4 | WH/hierarchical *Afa*, CUSUM-gated \(\mu_3\), hysteresis |

**v1:** | Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|----------:|----------:|----------:|
| 1D ε-Greedy | 60.34 | 42.4 | 30.0 | 98.1 |
| 1D UCB1 | 50.76 | 60.3 | 84.4 | 100.5 |
| Discounted TS (Bayesian) | 41.68 | 71.7 | 55.9 | 82.5 |
| Evidential+K (Uniform Ablation) | 68.87 | 26.9 | 20.4 | 56.2 |
| Evidential+K + Afa F2^4 XOR | 68.62 | 25.2 | 19.4 | 56.4 |  
**v2:** **Structured / opposition flips**

| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|----------:|----------:|----------:|
| 1D ε-Greedy | 36.94 | 71.4 | 18.2 | 56.0 |
| Sliding-Window UCB (W=50) | 22.22 | 70.6 | 11.4 | 73.5 |
| Tuned Discounted TS (γ=0.98) | 22.44 | 104.0 | 21.7 | 70.0 |
| Evidential+K + Rand Perm | 46.80 | 51.0 | 14.9 | 50.2 |
| Evidential+K + Afa F2^4 XOR | 47.42 | 51.5 | 15.5 | 50.6 |

**Uniform flips**

| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|----------:|----------:|----------:|
| 1D ε-Greedy | 38.73 | 68.3 | 29.6 | 51.2 |
| Sliding-Window UCB (W=50) | 22.76 | 72.8 | 14.7 | 70.6 |
| Tuned Discounted TS (γ=0.98) | 23.81 | 99.3 | 25.7 | 67.8 |
| Evidential+K + Rand Perm | 49.89 | 46.5 | 22.7 | 46.5 |
| Evidential+K + Afa F2^4 XOR | 48.48 | 49.5 | 22.8 | 47.5 |

Stationary EMA-gate check: **5.92** mean false alarms / 300 steps | stationary opt acc **65.29%**.  
**v3:** | n | States | Flat Acc % | Bit Acc % | Flat Rec | Bit Rec | DTS Acc % | SW-UCB Acc % |
|-------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| 4 | 16 | 58.69 | 25.83 | 50.5 | 93.1 | 12.40 | 18.93 |
| 6 | 64 | 11.86 | 12.68 | 130.1 | 107.5 | 2.13 | 1.51 |
| 8 | 256 | 2.47 | 5.81 | 196.0 | 164.3 | 0.36 | 0.40 |  
**v4 scaling:** **Standard flip horizon** (`max(150, 25n)`)

| n | States | V4 Bit % | V4 Exact % | V4 Rec | Flat Exact % | Bit-V3 Exact % | DTS % | SW-UCB % |
|-------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| 4 | 16 | 69.14 | 30.55 | 81.2 | 50.56 | 23.70 | 12.79 | 17.77 |
| 6 | 64 | 64.24 | 10.95 | 106.3 | 12.83 | 12.72 | 1.70 | 1.53 |
| 8 | 256 | 62.63 | 3.94 | 167.4 | 3.71 | 5.24 | 0.43 | 0.42 |

**Long horizon** (`T_flip = 400`)

| n | States | V4 Bit % | V4 Exact % | V4 Rec | Flat Exact % | Bit-V3 Exact % | DTS % | SW-UCB % |
|-------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| 4 | 16 | 83.39 | 61.53 | 83.7 | 69.94 | 60.15 | 13.24 | 19.75 |
| 6 | 64 | 71.78 | 27.13 | 203.9 | 21.27 | 28.54 | 1.98 | 1.57 |
| 8 | 256 | 64.32 | 8.69 | 308.1 | 2.82 | 7.63 | 0.41 | 0.43 |

*n=8 hierarchical* 𝔽₂⁴×𝔽₂⁴ exact-match: 2.32% (std, bit 58.02%, rec 196.8) / 4.44% (long, bit 59.47%, rec 390.8).  
**v4 C₃:** | Agent | Opt Acc % | Recovery | Persev | Triggers |
|-------|----------:|----------:|----------:|----------:|
| 1D ε-Greedy | 82.51 | 10.7 | 30.6 | 0.0 |
| 1D UCB1 | 72.55 | 29.2 | 90.2 | 0.0 |
| Discounted TS | 75.40 | 20.8 | 66.5 | 0.0 |
| Evidential (b,d,u) + C₃ Afa | 82.71 | 16.3 | 51.8 | 30.1 |
| μ₃ + Indicative-Zero router | 76.35 | 4.3 | 18.4 | 32.6 |
| μ₃ + ZeroHub + CUSUM gate | 91.81 | 6.5 | 34.1 | 5.3 |  
**v4 hysteresis:** | Agent | Opt Acc % | Recovery | |winding| |
|-------|----------:|----------:|----------:|
| 1D ε-Greedy | 68.82 | 5.3 | 0.0 |
| 1D UCB1 | 66.83 | 14.7 | 0.0 |
| Passive (state, tag) | 67.00 | 6.0 | 0.0 |
| Coupled ℝ≥0 ⋊ C₃ | 69.21 | 3.1 | 323.0 |

![v4 scaling](../figures/fig4_v4_scaling.png)  
![C₃ + hysteresis](../figures/fig5_c3_and_hysteresis.png)

---

## 5. Honest takeaways (no invented digits)

1. **Algebra first.** If your triad arithmetic fails associativity or crushes \(|\) to \(0\), metacognition on top is cosmetic.

2. **CUSUM on \(K\) works when drift is calibrated**—wide near-zero-FA band in phase diagram (v3); v4 **gates** \(\mu_3\) rotation behind it to stop stationary over-triggering.

3. **Credit assignment dominated v3 scaling.** Residual RLS + structured XOR beats bulk bit credit at \(n=8\), but **at n=8 standard, V4 exact 3.94% vs flat 3.71% (bit-acc 62.63%; long-horizon exact 8.69% vs flat 2.82%) — O(n) helps but exact-match remains SNR-limited** — low \(\Delta p=(1-2p)/n\) is still brutal.

4. **Flat search wins tiny \(2^n\).** At \(n=4\), **at n=4 standard, flat exact-match 50.56% beats Walsh–Hadamard V4 30.55% (V4 bit-acc still 69.14%)** — don’t claim \(O(n)\) miracles when enumeration is cheap.

5. **Symmetry match matters.** CUSUM-gated \(\mu_3\) on cyclic \(C_3\) rewards: **CUSUM-gated μ₃+ZeroHub reaches 91.81% opt acc (vs ε-Greedy 82.51%; EMA μ₃ 76.35%) with recovery 6.5 steps and 5.3 mean triggers (EMA μ₃: 4.3 rec, 32.6 trig)**. Holonomy on hysteresis loops: **Coupled ℝ≥0 ⋊ C₃ leads hysteretic loop at 69.21% acc / 3.1 recovery vs ε-Greedy 68.82% / 5.3 (unique nonzero mean |winding|=323.0)**.

---

## 6. What we want from you

- Counterexamples to `ZeroHub` routing policies  
- Cleaner maps \((b,d,u) \to \mu_3\)  
- Non-Bernoulli drifts for \(K_t\)  
- Real neurosymbolic stacks that log `ZeroHub.traces`

PRs and hostile review welcome.

**Repo:** https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative  
**Paper draft:** `paper/main.tex` (arXiv skeleton; same placeholders)

---

*Chidiebere Okoene · MIT license · figures in `figures/`*