# afa-evidential-metacognition-pleccative

[Open the Pleccative Expression Player](https://chidiokoene.github.io/afa-evidential-metacognition-pleccative/?launch) · [Direct GitHub Pages backup](https://chidiokoene.github.io/afa-evidential-metacognition-pleccative/) · [Primary site](https://pleccative-four-operations.amusedgala3.chatgpt.site/)

**Our hypothesis** is that a zero reading can hide meaningful differences. In the 3D model, an empty state `(0, 0, 0)` and balanced quantities `(4, 4, 0)` both read as zero. At **Indicative Zero**, the remaining magnitude can follow the positive, negative, or pleccative arm. Try `−4 + 8` with **Pause at the hub** enabled. Route the last four units to the pleccative arm to reach `(4, 4, 4)`.

Share the first link for automatic fallback. If the primary player does not respond within nine seconds, the link opens the standalone GitHub Pages version.

[Run the player locally](player/README.md#run-locally) or [explore the arithmetic source](player/arithmetic.js).

Neurosymbolic metacognition prototype combining:

1. **Subjective Logic / evidential `(b, d, u)` simplex** — 120° geometry with `b + d + u = 1`, treating uncertainty/neutrality as a first-class third epistemic axis.
2. **Dempster–Shafer conflict gate** — conflict mass `K` at the simplex hub, with a **calibrated CUSUM** detector that separates silent regime flips from stationary observation noise.
3. **Igbo *Afa*-inspired / Walsh–Hadamard explorers** over `𝔽₂ⁿ` (half-space probes + hierarchical `𝔽₂⁴ × 𝔽₂⁴` for `n=8`), paired with a 1D digital-twin readout (`Space → ℝ`).
4. **Pleccative Arithmetic / Indicative Zero / Intentional Logic** — 3-ray Y-numbers with intentional `dest`, a routing hub at `0`, the `μ₃` / Eisenstein lift `a + bω + cω²`, and the coupled semidirect product `ℝ_{≥0} ⋊ C₃` with holonomy.

Publication suite: [`paper/`](paper/) (arXiv draft), [`docs/`](docs/) (Medium + X), [`figures/`](figures/) (300 DPI PNG + vector PDF).

## Quickstart

```bash
# Python >= 3.10
pip install -e ".[dev]"

# Unit tests (includes pleccative axiom suite + v4 probes)
pytest

# Full reproduction (writes publication plots + JSON/CSV under results/ and figures/)
python -m benchmarks.run_all
python -m benchmarks.make_figures   # conceptual fig1–fig3

# Individual suites
python -m benchmarks.run_v1
python -m benchmarks.run_v2
python -m benchmarks.run_v3
python -m benchmarks.run_v4
python -m benchmarks.run_pleccative_cyclic
```

Or with `uv`:

```bash
uv pip install -e ".[dev]"
uv run pytest
uv run python -m benchmarks.run_all
```

## Package layout

```
src/afa_metacog/
  evidential.py   # (b,d,u) opinions, Dempster K, 1D projection, simplex plot coords
  cusum.py        # Calibrated CUSUM + EMA conflict gates; δ = 2p(1-p) + margin
  explorer.py     # Flat / bit-factorized / Walsh–Hadamard / hierarchical F₂⁴×F₂⁴ explorers
  environments.py # Flat, Hamming, linear, stationary, C₃ cyclic, hysteretic loop
  baselines.py    # ε-Greedy, UCB1, Sliding-Window UCB, Discounted TS
  pleccative.py   # PleccativeNumber, ZeroHub, TriadicPhasor, CoupledPleccative
  routers.py      # CUSUM-gated μ₃, CoupledSemidirectController, PassiveTagBaseline
  metrics.py      # Summary helpers
benchmarks/       # run_v1…v4, run_pleccative_cyclic, make_figures, run_all
tests/            # simplex / K / XOR / CUSUM / pleccative / v4 probes / reproducibility
figures/          # publication diagrams (PNG + PDF/SVG-ready PDF)
paper/            # arXiv draft (main.tex, refs.bib)
docs/             # Medium + X article + launch post
results/          # committed plots + JSON/CSV from the reproduction below
```

## Mathematical formulation

### Evidential simplex

Positive/negative evidence counts `(pos, neg)` map to Subjective Logic opinions via prior weight `W`:

\[
b = \frac{\mathrm{pos}}{\mathrm{pos}+\mathrm{neg}+W},\quad
d = \frac{\mathrm{neg}}{\mathrm{pos}+\mathrm{neg}+W},\quad
u = \frac{W}{\mathrm{pos}+\mathrm{neg}+W}.
\]

1D digital-twin readout (base rate \(a=1/2\)): \(E = b + a\,u\).

### Dempster conflict

Observation \(r\in\{+1,-1\}\) is a dogmatic opinion. Conflict mass:

\[
K = b_{\mathrm{old}}\,d_{\mathrm{new}} + d_{\mathrm{old}}\,b_{\mathrm{new}}\in[0,1].
\]

### Calibrated CUSUM

\[
S_t = \max\bigl(0,\; S_{t-1} + K_t - \delta\bigr),\qquad
\delta = 2p(1-p) + \mathrm{margin}.
\]

Fire when \(S_t > H\). Under stationary Bernoulli noise rate \(p\), \(\delta\) sits above the conflict floor so expected drift is negative; sustained post-flip conflict drives \(S_t\) up.

### Bit-factorized `𝔽₂ⁿ` explorer (credit-assignment fix)

Match-fraction rewards are linear on ±1 bit features \(x(a),\theta\in\{\pm1\}^n\):

\[
\mathbb{E}[R\mid a] = \frac{1-2p}{n}\, x(a)\cdot\theta.
\]

The open v3 failure mode — crediting **all** \(n\) bits on a `+1` — reinforced wrong bits whenever \(n-1\) bits already matched. This repo replaces that with:

1. **Residual RLS** on the linear twin (a `+1` already explained by the prediction barely moves weights).
2. **Structured XOR probes** (polarity + single-bit masks) with budget \(\Theta(n)\).
3. **Hamming-ball-1 local refinement** (\(n+1\) candidates) before exploit.
4. **Failure-armed CUSUM** to restart O(n) recovery after silent flips.

At the classic Afa base (`n=4`, 16 states) the agent also runs a full descending-Hamming-weight XOR sweep.

## Reproduced benchmark tables

Numbers below are from `python -m benchmarks.run_all` (committed under `results/`).

### v1 — flat 16-rule bandit (80 seeds, 600 steps, flip every 120)

| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|--------------:|-----------:|------------:|
| 1D ε-Greedy | 60.34 | 42.4 | 30.0 | 98.1 |
| 1D UCB1 | 50.76 | 60.3 | 84.4 | 100.5 |
| Discounted TS (Bayesian) | 41.68 | 71.7 | 55.9 | 82.5 |
| Evidential+K (Uniform Ablation) | 68.87 | 26.9 | 20.4 | 56.2 |
| Evidential+K + Afa F₂⁴ XOR | 68.62 | 25.2 | 19.4 | 56.4 |

![v1 results](results/v1_results.png)

### v2 — structured Hamming rewards (80 seeds)

**Structured / opposition flips (Hamming ≥ 3)** — best TS γ = 0.98:

| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|--------------:|-----------:|------------:|
| 1D ε-Greedy | 36.94 | 71.4 | 18.2 | 56.0 |
| Sliding-Window UCB (W=50) | 22.22 | 70.6 | 11.4 | 73.5 |
| Tuned Discounted TS (γ=0.98) | 22.44 | 104.0 | 21.7 | 70.0 |
| Evidential+K + Rand Perm | 46.80 | 51.0 | 14.9 | 50.2 |
| Evidential+K + Afa F₂⁴ XOR | 47.42 | 51.5 | 15.5 | 50.6 |

**Uniform flips** — best TS γ = 0.98:

| Agent | Opt Acc % | Post-Flip Rec | Persev Err | Ambig Picks |
|-------|----------:|--------------:|-----------:|------------:|
| 1D ε-Greedy | 38.73 | 68.3 | 29.6 | 51.2 |
| Sliding-Window UCB (W=50) | 22.76 | 72.8 | 14.7 | 70.6 |
| Tuned Discounted TS (γ=0.98) | 23.81 | 99.3 | 25.7 | 67.8 |
| Evidential+K + Rand Perm | 49.89 | 46.5 | 22.7 | 46.5 |
| Evidential+K + Afa F₂⁴ XOR | 48.48 | 49.5 | 22.8 | 47.5 |

Stationary EMA-gate check (0 flips, 300 steps, 50 seeds): **5.92** mean false alarms / 300 steps | stationary opt acc **65.29%**.

![v2 results](results/v2_results.png)

### v3 — scaling + calibrated CUSUM (40 seeds)

Flip interval scales as `max(150, 25n)` so O(n) methods have room while O(2ⁿ) remains starved.

| n | States | Flat Acc % | Bit Acc % | Flat Rec | Bit Rec | DTS Acc % | SW-UCB Acc % |
|--:|-------:|-----------:|----------:|---------:|--------:|----------:|-------------:|
| 4 | 16 | 58.69 | 25.83 | 50.5 | **93.1** | 12.40 | 18.93 |
| 6 | 64 | 11.86 | **12.68** | 130.1 | **107.5** | 2.13 | 1.51 |
| 8 | 256 | 2.47 | **5.81** | 196.0 | **164.3** | 0.36 | 0.40 |

Findings:

- **Credit-assignment fix works for scaling**: at `n=8` (full 256-state Afa space) bit-factorized **beats flat** on accuracy (5.81% vs 2.47%) and improves recovery (164.3 vs 196.0).
- **Recovery / accuracy advantage appears by `n=6`** (12.68% vs 11.86%; 107.5 vs 130.1 recovery).
- At `n=4`, flat O(16) enumeration remains strongest on raw accuracy (expected when \(2^n\) is tiny); bit-factorized still **beats DTS and Sliding-Window UCB**.
- Bit recovery grows much slower than flat as \(n: 4\to8\), consistent with O(n) vs O(2ⁿ) exploration after flips.

#### CUSUM phase diagram

Drift \(\delta = 2p(1-p) + 0.10\). At the historical cell **`p=0.15`, `H=1.5`**: **0.77** false alarms / 300 steps (down from ~3.76 in the preliminary script).

Near-zero-FA operating regime (examples):

| p | H | δ | FA / 300 | Detection delay |
|--:|--:|--:|---------:|----------------:|
| 0.15 | 2.8 | 0.355 | 0.03 | 13.1 |
| 0.15 | 3.5 | 0.355 | **0.00** | 17.0 |
| 0.15 | 4.5 | 0.355 | **0.00** | 21.1 |
| 0.10 | 3.5 | 0.280 | **0.00** | 12.4 |
| 0.20 | 3.5 | 0.420 | **0.00** | 15.6 |

![v3 scaling + FA phase diagram](results/v3_scaling.png)

![v3 detection delay](results/v3_cusum_delay.png)

## Design notes: open v3 problems → v4 upgrades

1. **Bit-factorized scaling** — single-bit probes are SNR-starved at `n=8` (\(\Delta p = (1-2p)/n\)). v4 adds orthogonal **Walsh–Hadamard half-space probes** plus an Igbo *Afa* **`𝔽₂⁴ × 𝔽₂⁴` hierarchical** explorer, with **hard RLS covariance reset** on CUSUM fire.
2. **CUSUM calibration** — \(\delta = 2p(1-p) + \mathrm{margin}\) with tuned `H` yields a near-zero-FA band. v4 reuses that operating point to **gate μ₃'s ω-rotation**, killing plateau over-triggering on the `C₃` cyclic regime.
3. **Expressiveness litmus** — v4 adds `CoupledPleccative` (`ℝ_{≥0} ⋊ C₃`) with holonomy and `HystereticLoopEnv`, where path-dependent dwell after zero-crossings rewards coupled steering over memoryless / passive `(state, tag)` baselines.

### v4 — Walsh–Hadamard / hierarchical scaling (40 seeds)

**Standard horizon** (`max(150, 25n)`):

| n | States | V4 Bit % | V4 Exact % | V4 Rec | Flat Exact % | Bit-V3 Exact % | DTS % | SW-UCB % |
|--:|-------:|---------:|-----------:|-------:|-------------:|---------------:|------:|---------:|
| 4 | 16 | 69.14 | 30.55 | 81.2 | 50.56 | 23.70 | 12.79 | 17.77 |
| 6 | 64 | 64.24 | 10.95 | 106.3 | 12.83 | 12.72 | 1.70 | 1.53 |
| 8 | 256 | 62.63 | 3.94 | 167.5 | 3.71 | 5.24 | 0.43 | 0.42 |

**Long horizon** (`T_flip = 400`):

| n | States | V4 Bit % | V4 Exact % | V4 Rec | Flat Exact % | Bit-V3 Exact % | DTS % | SW-UCB % |
|--:|-------:|---------:|-----------:|-------:|-------------:|---------------:|------:|---------:|
| 4 | 16 | 83.39 | 61.53 | 83.7 | 69.94 | 60.15 | 13.24 | 19.75 |
| 6 | 64 | 71.78 | **27.13** | 203.9 | 21.27 | 28.54 | 1.98 | 1.57 |
| 8 | 256 | 64.32 | **8.69** | 308.1 | 2.82 | 7.63 | 0.41 | 0.43 |

Honest nulls: at `n=4` flat O(16) still wins exact-match; at `n=8` exact-match stays SNR-limited even though per-bit Hamming accuracy holds ~63–64% and long-horizon V4 beats flat (8.69% vs 2.82%). Hierarchical `𝔽₂⁴×𝔽₂⁴` at `n=8`: 2.32% / 4.44% exact (std / long).

![v4 scaling](figures/fig4_v4_scaling.png)

### v4 — CUSUM-gated μ₃ on the `C₃` cyclic regime (80 seeds)

| Agent | Opt Acc % | Recovery | Persev | Triggers |
|-------|----------:|---------:|-------:|---------:|
| 1D ε-Greedy | 82.51 | 10.7 | 30.6 | 0.0 |
| 1D UCB1 | 72.55 | 29.2 | 90.2 | 0.0 |
| Discounted TS | 75.40 | 20.8 | 66.5 | 0.0 |
| Evidential `(b,d,u)` + C₃ Afa | 82.71 | 16.3 | 51.8 | 30.1 |
| μ₃ + Indicative-Zero (EMA) | 76.35 | **4.3** | **18.4** | 32.7 |
| **μ₃ + ZeroHub + CUSUM gate** | **91.81** | 6.5 | 34.1 | 5.3 |

CUSUM gating closes the accuracy gap while preserving fast recovery: **91.81%** beats ε-Greedy (**82.51%**) with recovery **6.5** vs **10.7**, and cuts EMA μ₃ triggers **32.7 → 5.3**.

### v4 — Coupled `ℝ_{≥0} ⋊ C₃` on the hysteretic loop (60 seeds)

| Agent | Opt Acc % | Recovery | mean \|winding\| |
|-------|----------:|---------:|-----------------:|
| 1D ε-Greedy | 68.82 | 5.3 | 0.0 |
| 1D UCB1 | 66.83 | 14.7 | 0.0 |
| Passive `(state, tag)` | 67.00 | 6.0 | 0.0 |
| **Coupled ℝ≥0 ⋊ C₃** | **69.21** | **3.1** | **323.0** |

![v4 C₃ + hysteresis](figures/fig5_c3_and_hysteresis.png)

### Conceptual figures

| Figure | Description |
|--------|-------------|
| ![geometry](figures/fig1_geometry_lift.png) | Geometric lift: scalar 0 → Y-tripod → μ₃ vs `(b,d,u)` |
| ![architecture](figures/fig2_architecture_loop.png) | 3-layer neurosymbolic digital twin |
| ![CUSUM phase](figures/fig3_cusum_phase.png) | Calibrated CUSUM FA / detection-delay phase diagram |

## Pleccative Arithmetic, Indicative Zero, and Intentional Logic

Three related structures live in `src/afa_metacog/pleccative.py`, with executable axiom checks in `tests/test_pleccative_algebra.py`.

### `PleccativeNumber(arm, mag, dest='?')`

A 3-ray Y-shaped number: `arm ∈ {'+', '-', '|'}`, `mag ≥ 0`, plus intentional destination `dest ∈ {'+', '-', '|', '?'}`.

- `dest = '?'` — open / exploratory intention (does not pre-commit the end from the beginning).
- Bound `dest ∈ {'+', '-', '|'}` — directional intention used by the hub when addition crosses zero.

### Indicative Zero (`ZeroHub`)

`0` is a **3-way routing hub**, not a scalar annihilator. When addition crosses zero (e.g. `-4 + 8`):

| Intention | Behavior |
|-----------|----------|
| Bound `dest='+'` | Route overshoot → `PleccativeNumber('+', 4, dest='+')` |
| Bound `dest='-'` / `'\|'` | Route onto that arm |
| Exploratory `dest='?'` | Return a `BranchingResult` superposition (or a pluggable policy such as cyclic `C₃`) — **never** silently collapse to `+4` |

Operators `+`, `-`, `*`, `/` document how `arm` and `dest` propagate; `ZeroHub.traces` / `last_trace()` expose inspection records.

### `TriadicPhasor` (`μ₃` / Eisenstein lift)

Exact 3-way symmetric numbers \(a + b\omega + c\omega^2\) with \(\omega = e^{i 2\pi/3}\) and the cyclotomic identity \(1 + \omega + \omega^2 = 0\). Closed under `+`/`*`, associative and commutative, with `rotate_c3()` implementing multiplication by \(\omega\), plus projections to \(\mathbb{C}\) and \(\mathbb{R}\).

### Axiom comparison

| Structure | Associativity | Commutativity | Neutrality (`\|` / `u`) | Zero behavior |
|-----------|:-------------:|:-------------:|:-----------------------:|---------------|
| Naive 1D / snap-Y | ✗ counterexample `(-3+5)+\|4 ≠ -3+(5+\|4)` | Snap-add yes; 1D product loses `\|` | Annihilated (`\|→0`) | Scalar cancel |
| Indicative-Zero + intentional `dest` | Holds on same-arm; cross-arm needs `dest` / policy | Same-arm yes | Preserved as third ray | Hub routes by `dest` |
| `μ₃` Eisenstein | ✓ | ✓ | Three coeffs; \(1+\omega+\omega^2=0\) | Kernel / cyclotomic zero |
| `CoupledPleccative` `ℝ_{≥0} ⋊ C₃` | Semidirect product | Phase compose in `C₃` | Phase + magnitude couple | Holonomy / winding on cross |
| `(b,d,u)` simplex | Convex combo (not a ring) | Symmetric in evidence | `u` first-class; \(b+d+u=1\) | Hub of the simplex |

Concrete checks: bound `-4+8` → `+4`; exploratory `-4+8` → `BranchingResult`; `π(b,d,u)=b-d` leaves neutrality orthogonal (`π(0,0,1)=0`).

### 3-way cyclic regime results

`python -m benchmarks.run_pleccative_cyclic` (80 seeds, 600 steps, flip every 100) evaluates a circulant rock-paper-scissors / 120° phase-shift bandit where optimal phase advances `0→1→2→0`. The `μ₃` + Indicative-Zero router rotates belief by \(\omega\) on conflict (mass transfers with the environment); the evidential agent explores in `C₃` order (Afa cyclic algebra on `|A|=3`).

| Agent | Opt Acc % | Post-Flip Rec | Persev Err |
|-------|----------:|--------------:|-----------:|
| 1D ε-Greedy | 83.54 | 9.1 | 31.5 |
| 1D UCB1 | 73.15 | 28.8 | 89.7 |
| Discounted TS | 75.58 | 20.1 | 67.0 |
| Evidential `(b,d,u)` + C₃ Afa | 82.51 | 16.0 | 50.8 |
| **μ₃ + Indicative-Zero router** | 76.31 | **4.2** | **16.6** |

The μ₃ / Indicative-Zero head trades a few accuracy points for the fastest post-flip recovery and lowest perseveration — the expected signature when `C₃` 120° symmetry of the belief matches the generative process.

![pleccative cyclic results](results/pleccative_cyclic_results.png)

## Publication suite

- **arXiv draft:** [`paper/main.tex`](paper/main.tex) + [`paper/refs.bib`](paper/refs.bib)
- **Medium deep-dive:** [`docs/medium_article.md`](docs/medium_article.md)
- **X Article + launch post:** [`docs/x_article.md`](docs/x_article.md), [`docs/x_post.md`](docs/x_post.md)
- **Figures:** [`figures/`](figures/) (`fig1`–`fig5`, PNG @ 300 DPI + PDF)

All tables above are reproduced by `python -m benchmarks.run_all` (committed under `results/` and `figures/`).

## License

Code in this repository is licensed under the [Apache License 2.0](LICENSE). The accompanying manuscript and diagrams are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
