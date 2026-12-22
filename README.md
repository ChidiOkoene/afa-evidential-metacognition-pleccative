# afa-evidential-metacognition-pleccative

Neurosymbolic metacognition prototype combining:

1. **Subjective Logic / evidential `(b, d, u)` simplex** — 120° geometry with `b + d + u = 1`, treating uncertainty/neutrality as a first-class third epistemic axis.
2. **Dempster–Shafer conflict gate** — conflict mass `K` at the simplex hub, with a **calibrated CUSUM** detector that separates silent regime flips from stationary observation noise.
3. **Igbo *Afa*-inspired cyclic explorer** over `𝔽₂ⁿ` (XOR bit-flip algebra), paired with a 1D digital-twin readout (`Space → ℝ`).

## Quickstart

```bash
# Python >= 3.10
pip install -e ".[dev]"

# Unit tests
pytest

# Full reproduction (writes publication plots + JSON/CSV under results/)
python -m benchmarks.run_all

# Individual suites
python -m benchmarks.run_v1
python -m benchmarks.run_v2
python -m benchmarks.run_v3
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
  explorer.py     # Flat F₂ⁿ XOR / rand-perm explorers + bit-factorized residual RLS agent
  environments.py # Flat, Hamming-structured, linear match-fraction, stationary envs
  baselines.py    # ε-Greedy, UCB1, Sliding-Window UCB, Discounted TS
  metrics.py      # Summary helpers
benchmarks/       # run_v1.py, run_v2.py, run_v3.py, run_all.py
tests/            # simplex / K / XOR / CUSUM / reproducibility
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
| 4 | 16 | 56.14 ± 2.03 | 29.19 ± 2.33 | 53.5 | **83.0** | 12.90 | 19.45 |
| 6 | 64 | 13.64 ± 1.79 | 12.97 ± 1.06 | 126.4 | **98.4** | 1.90 | 1.54 |
| 8 | 256 | 2.04 ± 0.65 | **5.28 ± 0.56** | 193.5 | **169.6** | 0.46 | 0.39 |

Findings:

- **Credit-assignment fix works for scaling**: at `n=8` (full 256-state Afa space) bit-factorized **beats flat** on accuracy (5.28% vs 2.04%) and improves recovery (169.6 vs 193.5).
- **Recovery advantage appears by `n=6`** (98.4 vs 126.4) even while accuracy is within SE of flat.
- At `n=4`, flat O(16) enumeration remains strongest on raw accuracy (expected when \(2^n\) is tiny); bit-factorized still **beats DTS and Sliding-Window UCB**.
- Bit recovery grows much slower than flat as \(n: 4\to8\) (83 → 170 vs 53 → 193), consistent with O(n) vs O(2ⁿ) exploration after flips.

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

## Design notes on the two open v3 problems

1. **Bit-factorized scaling** — investigated bulk-credit, leave-one-out likelihood, pure contrastive probes, and residual RLS. Residual RLS + Hamming-ball-1 refine gave the best exact-match scaling under the linear match-fraction environment; single-bit contrastive probes alone are noise-limited at `n=8` (\(\Delta p = (1-2p)/n\)).
2. **CUSUM calibration** — setting \(\delta\) from \(2p(1-p)\) (plus margin) and sweeping \(H\) yields a clean phase diagram with a wide near-zero-FA band at modest detection delay (~10–20 steps).

## License

MIT
