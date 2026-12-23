# Launch post (single)

Your metacognitive layer still does \(-4+8=+4\) on a line.

We open-sourced a neurosymbolic twin that treats **zero as a 3-way router** (Indicative Zero), couples Subjective Logic conflict \(K\) to **calibrated CUSUM**, and explores \(\mathbb{F}_2^n\) with Igbo *Afa*-style XOR + Walsh–Hadamard probes.

Pleccative arithmetic · μ₃ Eisenstein · holonomy on \(\mathbb{R}_{\geq 0}\rtimes C_3\).

Benchmarks v1–v4 (numbers landing soon): **CUSUM-gated μ₃+ZeroHub reaches 91.81% opt acc (vs ε-Greedy 82.51%; EMA μ₃ 76.35%) with recovery 6.5 steps and 5.3 mean triggers (EMA μ₃: 4.3 rec, 32.6 trig)** on cyclic \(C_3\); honest nulls at flat \(n{=}4\) and \(n{=}8\) SNR.

Break our algebra or improve the drift:  
https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative

---

# Thread alternative (5 posts)

## 1/5

Hot take: if your “uncertainty” is just a small number near 0 on the real line, you’ve already **collapsed** \(+\), \(-\), and “don’t know.”

Non-stationary bandits punish that—silent flips look like noise; ambiguity looks like weak belief.

We built a reproducible stack that refuses scalar annihilation. Thread 🧵

## 2/5

**Pleccative numbers** = 3-ray Y + intentional `dest` (`?` = not committed).

**Indicative Zero** (`ZeroHub`): crossing 0 **routes** overshoot (or branches)—no silent \(-4+8\to+4\).

Snap-Y fails associativity: \((-3+5)+|4 \neq -3+(5+|4)\).

Exact lifts: μ₃ in \(\mathbb{Z}[\omega]\) and \((b,d,u)\) simplex.

## 3/5

**Neurosymbolic twin**

• Downstairs: 1D readout from Subjective Logic  
• Mezzanine: Dempster \(K\) → CUSUM, \(\delta=2p(1-p)+\mathrm{margin}\)  
• Upstairs: \(\mathbb{F}_2^n\) *Afa* explorer, WH probes at \(n=8\)

On alarm: ω-rotate μ₃, reset RLS, re-probe.

## 4/5

We ran v1–v4 bandits (tables filling: **| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|----------:|----------:|----------:|
| 1D ε-Greedy | 60.34 | 42.4 | 30.0 | 98.1 |
| 1D UCB1 | 50.76 | 60.3 | 84.4 | 100.5 |
| Discounted TS (Bayesian) | 41.68 | 71.7 | 55.9 | 82.5 |
| Evidential+K (Uniform Ablation) | 68.87 | 26.9 | 20.4 | 56.2 |
| Evidential+K + Afa F2^4 XOR | 68.62 | 25.2 | 19.4 | 56.4 |** … **| Agent | Opt Acc % | Recovery | |winding| |
|-------|----------:|----------:|----------:|
| 1D ε-Greedy | 68.82 | 5.3 | 0.0 |
| 1D UCB1 | 66.83 | 14.7 | 0.0 |
| Passive (state, tag) | 67.00 | 6.0 | 0.0 |
| Coupled ℝ≥0 ⋊ C₃ | 69.21 | 3.1 | 323.0 |**).

**Honest limits (no hype):**  
• Flat \(n{=}4\): **at n=4 standard, flat exact-match 50.56% beats Walsh–Hadamard V4 30.55% (V4 bit-acc still 69.14%)** — \(O(2^n)\) still hurts when \(n\) is tiny.  
• \(n{=}8\) SNR: **at n=8 standard, V4 exact 3.94% vs flat 3.71% (bit-acc 62.63%; long-horizon exact 8.69% vs flat 2.82%) — O(n) helps but exact-match remains SNR-limited** — thin per-bit signal is thin.  
• Wins cluster where symmetry matches: **CUSUM-gated μ₃+ZeroHub reaches 91.81% opt acc (vs ε-Greedy 82.51%; EMA μ₃ 76.35%) with recovery 6.5 steps and 5.3 mean triggers (EMA μ₃: 4.3 rec, 32.6 trig)**, hysteresis **Coupled ℝ≥0 ⋊ C₃ leads hysteretic loop at 69.21% acc / 3.1 recovery vs ε-Greedy 68.82% / 5.3 (unique nonzero mean |winding|=323.0)**.

## 5/5

Code, figures, pytest algebra suite, `python -m benchmarks.run_all`:

https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative

Want to break `ZeroHub` routing or suggest a better conflict drift? **Technical critique invited** — issues/PRs.

Paper skeleton: `paper/main.tex`