# When Zero Is Not Zero: Pleccative Arithmetic, Igbo *Afa*, and a Neurosymbolic Twin That Refuses to Collapse

*A technical deep-dive on triadic belief, the Indicative Zero, and what broke (and fixed) across four benchmark generations. Exact reproduction numbers: **PLACEHOLDER** until the v4 run lands.*

![Geometric lift from scalar line to Y-tripod and μ₃/simplex](../figures/fig1_geometry_lift.png)

---

## The hook: your agent thinks \(-4 + 8 = +4\) is “obvious”

If you reduce belief to one number on a line, **zero becomes a black hole**. Evidence for, evidence against, and “I don’t know yet” all get squeezed into the same point. Cross zero during learning and the system **silently picks a sign**—exactly the scalar story behind \(-4 + 8 \rightarrow +4\).

I call the family of numbers that refuse that collapse **pleccative** (from Latin *plectere*, to braid): three rays at 120°, an intentional destination `dest`, and a routing hub at **Indicative Zero** instead of annihilation.

This article walks through:

1. Why scalar zero fails in **non-stationary** neurosymbolic loops.
2. How Hamilton’s quaternions and Igbo *Afa* both hint at **non-collapsing** structure.
3. The **digital twin** architecture we built (Subjective Logic + CUSUM + \(\mathbb{F}_2^n\) exploration).
4. Honest benchmark history **v1 → v4**—including runs where we **do not** win.

**Repository (code, figures, reproduction):**  
[https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative](https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative)

---

## The three-way collapse of scalar zero

Non-stationary bandits are the cleanest place to see the bug:

- The environment **flips** which arm (or bit pattern) is optimal.
- Your metacognitive layer spikes **conflict** when old evidence meets new observations.
- If conflict is projected to a scalar, **ambiguity looks like weak opposition** and **regime change looks like noise**.

Subjective Logic \((b,d,u)\) with \(b+d+u=1\) already gives a **third axis** \(u\) for uncertainty (Jøsang, *Subjective Logic*). Dempster’s conflict mass

\[
K = b_{\mathrm{old}} d_{\mathrm{new}} + d_{\mathrm{old}} b_{\mathrm{new}}
\]

is the right “something clashed” signal—but downstream you still lose if you **add on a line**.

**Pleccative numbers** keep a Y-shaped state: arms `+`, `-`, `|`, magnitude, and `dest ∈ {+, -, |, ?}`. The question mark is **intentional logic**: exploration without pre-committing the landing arm.

![Architecture loop](../figures/fig2_architecture_loop.png)

---

## Igbo *Afa*, Hamilton, and why history keeps rediscovering triads

### Hamilton at Broom Bridge (1843)

William Rowan Hamilton carved \(i^2 = j^2 = k^2 = ijk = -1\) into Broome Bridge—not because he loved graffiti, but because **rotation in 3D cannot be a single scalar**. Grassmann’s exterior algebra made the same protest: **opposition is not cancellation**.

### Igbo *Afa* as combinatorial exploration

*Afa* divination works over **finite symbolic algebras**—structured casting, not free-form prophecy. In code we borrow the **name** for:

- XOR walks on \(\mathbb{F}_2^n\) (bit-flip group),
- cyclic \(C_3\) exploration when rewards are 120° circulant,
- hierarchical \(\mathbb{F}_2^4 \times \mathbb{F}_2^4\) products at \(n=8\).

This is **engineering homage**, not an ethnographic paper. For philosophical complementarity, see Ezumezu reflection (Asouzu).

---

## Algebraic foundations (the litmus, not the lore)

### Snap-Y is not associative

Vector-add three rays, snap to the nearest, and you get a concrete counterexample:

\[
(-3 + 5) + |4 \neq -3 + (5 + |4).
\]

So “almost ring” Y arithmetic **fails** the expressiveness test.

### Two legitimate lifts

| Structure | What it fixes | Zero behavior |
|-----------|---------------|---------------|
| **μ₃** Eisenstein \(a+b\omega+c\omega^2\), \(\omega=e^{i2\pi/3}\) | Closed associative ring; \(\omega\)-rotation | Cyclotomic identity \(1+\omega+\omega^2=0\) |
| **\((b,d,u)\)** simplex | Uncertainty as barycentric coordinate | Hub of triangle, not line |

![CUSUM phase diagram](../figures/fig3_cusum_phase.png)

### Indicative Zero (`ZeroHub`)

`0` is a **router**:

- Bound `dest` → overshoot lands on chosen ray (e.g. `-4+8` with `dest='+'` → `+4`).
- Open `dest='?'` → `BranchingResult` (superposition or \(C_3\) policy)—**never** silent scalar collapse.

### CoupledPleccative: \(\mathbb{R}_{\geq 0} \rtimes C_3\)

For **hysteresis**—where path matters—we track **winding** on a semidirect product. Holonomy distinguishes “back to the same ray” with different history. That’s the v4 expressiveness litmus on `HystereticLoopEnv`.

---

## The neurosymbolic digital twin (three storeys)

**Downstairs:** 1D readout \(E = b + a u\) from Subjective Logic.

**Mezzanine:** Dempster \(K\) into **calibrated CUSUM**

\[
S_t = \max(0, S_{t-1} + K_t - \delta), \quad \delta = 2p(1-p) + \mathrm{margin}
\]

(Page’s CUSUM framework; drift calibrated so stationary noise **negative-drifts** \(S_t\).)

**Upstairs:** \(\mathbb{F}_2^n\) explorer—residual RLS (credit assignment), Walsh–Hadamard probes at low SNR, Igbo *Afa* schedules.

On CUSUM fire: \(\omega\)-rotate \(\mu_3\) belief, reset covariance, or re-run structured exploration.

---

## What broke in v1–v3 (and how v4 addressed it)

### v1 — flat 16-arm bandit

Evidential + conflict helped **ambiguity**; Afa XOR tied uniform ablations on accuracy. Baselines still competitive on recovery.

**| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|----------:|----------:|----------:|
| 1D ε-Greedy | 60.34 | 42.4 | 30.0 | 98.1 |
| 1D UCB1 | 50.76 | 60.3 | 84.4 | 100.5 |
| Discounted TS (Bayesian) | 41.68 | 71.7 | 55.9 | 82.5 |
| Evidential+K (Uniform Ablation) | 68.87 | 26.9 | 20.4 | 56.2 |
| Evidential+K + Afa F2^4 XOR | 68.62 | 25.2 | 19.4 | 56.4 |**

### v2 — structured Hamming flips

Structured opposition flips exposed discounted TS and SW-UCB behaviors; evidential + structured explore led on some slices, not all.

****Structured / opposition flips**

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

Stationary EMA-gate check: **5.92** mean false alarms / 300 steps | stationary opt acc **65.29%**.**

### v3 — scaling + calibrated CUSUM

**Credit assignment bug:** rewarding all \(n\) bits on a `+1` reinforced wrong bits when \(n-1\) already matched.

**Fix:** residual RLS + Hamming-ball-1 + XOR probes.

**Honest null:** at \(n=4\), flat \(O(2^n)\) still wins raw accuracy; bit-factorized wins recovery scaling at \(n=6,8\) but margins are thin at \(n=8\) SNR.

**| n | States | Flat Acc % | Bit Acc % | Flat Rec | Bit Rec | DTS Acc % | SW-UCB Acc % |
|-------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| 4 | 16 | 58.69 | 25.83 | 50.5 | 93.1 | 12.40 | 18.93 |
| 6 | 64 | 11.86 | 12.68 | 130.1 | 107.5 | 2.13 | 1.51 |
| 8 | 256 | 2.47 | 5.81 | 196.0 | 164.3 | 0.36 | 0.40 |**

### v4 — Walsh–Hadamard, CUSUM-gated μ₃, hysteresis

Three targeted upgrades:

1. **n=8 SNR starvation** → Walsh–Hadamard half-spaces + hierarchical *Afa*, hard RLS reset on CUSUM.
2. **μ₃ over-rotation** in stationary phases → gate \(\omega\)-step behind CUSUM.
3. **Holonomy litmus** → `CoupledPleccative` vs memoryless baselines.

****Standard flip horizon** (`max(150, 25n)`)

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

*n=8 hierarchical* 𝔽₂⁴×𝔽₂⁴ exact-match: 2.32% (std, bit 58.02%, rec 196.8) / 4.44% (long, bit 59.47%, rec 390.8).**  
**| Agent | Opt Acc % | Recovery | Persev | Triggers |
|-------|----------:|----------:|----------:|----------:|
| 1D ε-Greedy | 82.51 | 10.7 | 30.6 | 0.0 |
| 1D UCB1 | 72.55 | 29.2 | 90.2 | 0.0 |
| Discounted TS | 75.40 | 20.8 | 66.5 | 0.0 |
| Evidential (b,d,u) + C₃ Afa | 82.71 | 16.3 | 51.8 | 30.1 |
| μ₃ + Indicative-Zero router | 76.35 | 4.3 | 18.4 | 32.6 |
| μ₃ + ZeroHub + CUSUM gate | 91.81 | 6.5 | 34.1 | 5.3 |**  
**| Agent | Opt Acc % | Recovery | |winding| |
|-------|----------:|----------:|----------:|
| 1D ε-Greedy | 68.82 | 5.3 | 0.0 |
| 1D UCB1 | 66.83 | 14.7 | 0.0 |
| Passive (state, tag) | 67.00 | 6.0 | 0.0 |
| Coupled ℝ≥0 ⋊ C₃ | 69.21 | 3.1 | 323.0 |**

![v4 scaling](../figures/fig4_v4_scaling.png)

![C₃ and hysteresis](../figures/fig5_c3_and_hysteresis.png)

**Placeholder headlines (fill from CSV):**  
- C₃ cyclic regime: **CUSUM-gated μ₃+ZeroHub reaches 91.81% opt acc (vs ε-Greedy 82.51%; EMA μ₃ 76.35%) with recovery 6.5 steps and 5.3 mean triggers (EMA μ₃: 4.3 rec, 32.6 trig)**  
- Hysteresis expressiveness: **Coupled ℝ≥0 ⋊ C₃ leads hysteretic loop at 69.21% acc / 3.1 recovery vs ε-Greedy 68.82% / 5.3 (unique nonzero mean |winding|=323.0)**  
- Flat \(n=4\) null: **at n=4 standard, flat exact-match 50.56% beats Walsh–Hadamard V4 30.55% (V4 bit-acc still 69.14%)**  
- \(n=8\) SNR null: **at n=8 standard, V4 exact 3.94% vs flat 3.71% (bit-acc 62.63%; long-horizon exact 8.69% vs flat 2.82%) — O(n) helps but exact-match remains SNR-limited**

---

## Epistemology in one breath

- **Syādvāda:** conditional truth → `dest='?'`  
- **Peirce:** thirdness mediates conflict → CUSUM persistence as “habit”  
- **Reversal learning:** speed vs perseveration → metrics **Post-Flip Rec** and **Persev Err**

---

## Try it yourself

```bash
pip install -e ".[dev]"
pytest
python -m benchmarks.run_all
```

Figures land in `figures/`; tables in `results/`.

---

## Limitations (because hype kills science)

- Bandit-scale simulators, not a shipped LLM stack.
- Igbo references are **structural**, not anthropological claims.
- When \(2^n\) is small, **exhaustive flat search** is hard to beat (**at n=4 standard, flat exact-match 50.56% beats Walsh–Hadamard V4 30.55% (V4 bit-acc still 69.14%)**).
- Low per-bit SNR at \(n=8\) limits any \(O(n)\) method (**at n=8 standard, V4 exact 3.94% vs flat 3.71% (bit-acc 62.63%; long-horizon exact 8.69% vs flat 2.82%) — O(n) helps but exact-match remains SNR-limited**).

---

## Call for critique

If you have a cleaner morphism from \((b,d,u)\) to \(\mu_3\), a better drift than \(2p(1-p)\), or a counterexample to our snap-Y suite, open an issue or PR on the repo. The Indicative Zero is only useful if it survives hostile algebra.

**Repo:** [github.com/ChidiOkoene/afa-evidential-metacognition-pleccative](https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative)

---

*Author: Chidiebere Okoene. Bibliography keys match `paper/refs.bib` for the arXiv preprint (`paper/main.tex`).*