# Logical Claim Audit & Non-Overclaim Guardrails (v4 Updated — Ideation Camp)

Before locking the arXiv manuscript (`paper/main.tex`), Medium article (`docs/medium_article.md`), and X article + launch post (`docs/x_article.md`, `docs/x_post.md`), every claim must pass this validity checklist against the verified PR #1 + PR #2 (v4) results:

1. **Do NOT claim `Afa F_2^4 XOR` beat Uniform or Random Permutation in v1/v2.**
   - Evidence: v1 (`68.62%` XOR vs `68.87%` Uniform) and v2 (`47.42%` XOR vs `46.80%` Rand Perm) are statistical ties.
   - Valid claim: Flat `F_2^4` XOR matches without-replacement coverage; algebraic advantage requires bit-factorized compositional predicates (v3/v4).

2. **Do NOT claim `n = 8` (256-state Afa) is "solved" in exact match, and do NOT claim hierarchical `F_2^4 × F_2^4` outperformed Walsh–Hadamard under scalar feedback.**
   - Verified v4 evidence (`T_flip = 400`, 40 seeds): Walsh–Hadamard probing achieves **`64.32%` per-bit** and **`8.69%` exact match** at `n = 8` (**`3.1×`** Flat `2.82%` and **`21×`** DTS `0.41%`).
   - Critical premise check: Hierarchical `F_2^4 × F_2^4` scored `2.32%` / `4.44%` exact match under *single scalar global Hamming feedback*—confirming that the theoretical `4×` per-register SNR boost (`Δp_4 = (1-2p)/4`) requires **separate register-level feedback channels** (`r_L, r_R`), not a single scalar sum.

3. **v4 RESOLVED — `C_3` CUSUM-gated `μ_3 + ZeroHub` now dominates `ε-Greedy` on both accuracy and recovery.**
   - Verified v4 evidence (80 seeds): **`91.81%`** accuracy (vs `82.51%` `1D ε-Greedy` and `82.71%` `Evidential + C_3`, **`+9.3%`**), **`6.5`-step** recovery (vs `10.7`), cutting spurious triggers **`32.7 → 5.3`** (matching the 5 true flips).
   - Valid claim: Raw ungated `ZeroHub` paid a `-7.2%` steady-state over-switching tax in v3; adding the calibrated CUSUM conflict gate (`δ = 2p(1-p) + 0.10`, `H = 3.5`) eliminated spurious switching and turned `μ_3 + ZeroHub` into the clear winner on cyclic `C_3` regimes.

4. **v4 RESOLVED — Coupled Semidirect `ℝ_{≥0} ⋊ C_3` passes the Hamilton formal expressiveness test on hysteretic loops.**
   - Verified v4 evidence (60 seeds): **`69.21%`** accuracy and **`3.1`-step** recovery (vs `5.3` `ε-Greedy` and `6.0` `Passive (state, tag)`), with nonzero holonomy (`mean |winding| = 323.0` vs `0.0` for all passive/scalar baselines).
   - Valid claim: Bare `(arm, mag, dest)` remains a reducible product type `V × D` (syntactic sugar); genuine formal expressiveness arises specifically when magnitude/inertia and steering couple non-commutatively (`V ⋊ D`) with path holonomy.

5. **Rock-solid foundational claims (PR #1 + PR #2):**
   - Calibrated CUSUM conflict gate (`δ = 2p(1-p) + 0.10`, `H = 3.5`) achieves `0.00` false alarms / 300 steps across `p ∈ [0.10, 0.20]` with `12–17` step flip detection.
   - Unbundling scalar `0` into `(b, d, u)` + `K` cuts ambiguous-trap waste by `~40%` and perseverative errors by `~75%` vs UCB1.
   - Executable axiom suite proves 1D snap-Y non-associativity (`(-3+5)+|4 ≠ -3+(5+|4)`), `μ_3` Eisenstein closure, and `(b, d, u)` neutrality.
