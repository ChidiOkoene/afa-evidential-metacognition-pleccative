# Logical Claim Audit & Non-Overclaim Guardrails (Ideation Camp)

Before finalizing the arXiv manuscript, Medium article, and X article + launch post, every claim must pass this validity checklist:

1. **Do NOT claim `Afa F_2^4 XOR` beat Uniform or Random Permutation in v1/v2.**
   - Evidence: v1 (`68.62%` XOR vs `68.87%` Uniform) and v2 (`47.42%` XOR vs `46.80%` Rand Perm) are statistical ties.
   - Valid claim: Flat `F_2^4` XOR matches without-replacement coverage; algebraic advantage requires bit-factorized compositional predicates (v3/v4).
2. **Do NOT claim `n = 8` (256-state Afa) is "solved" using v3's `4.92%` exact-match number.**
   - Valid claim: v3 shows an early scaling crossover over flat search (`4.92%` vs `3.43%`), while revealing an information-theoretic SNR floor (`Δp = (1-2p)/n = 0.0875`) that v4 addresses via Walsh-Hadamard / hierarchical 4+4 probing and per-bit Hamming metrics.
3. **Do NOT claim `μ_3 + ZeroHub` dominates `ε-Greedy` on `C_3` until v4 CUSUM damping closes the `-7.2%` accuracy gap.**
   - Valid claim (v3): `μ_3 + ZeroHub` halves recovery time (`4.2` vs `9.1` steps) and perseveration (`16.6` vs `31.5`), at a steady-state over-switching tax (`76.31%` vs `83.54%`) that v4 tests gating with CUSUM (`H = 3.5`).
4. **Do NOT claim bare `(arm, mag, dest)` is a new branch of algebra.**
   - Valid claim (Theorem 2.3): A tagged tuple inspected externally at `0` is syntactic sugar (direct product `V × D`); genuine formal expressiveness requires coupled composition (`V ⋊ D` or holonomy invariant), explicitly tested in v4's hysteretic loop benchmark.
5. **Strongest rock-solid claims already verified in PR #1:**
   - Calibrated CUSUM conflict gate (`δ = 2p(1-p) + 0.10`, `H = 3.5`) achieves `0.00` false alarms / 300 steps across `p ∈ [0.10, 0.20]` with `12–17` step flip detection.
   - Unbundling scalar `0` into `(b, d, u)` + `K` cuts ambiguous-trap waste by `~40%` and perseverative errors by `~75%` vs UCB1.
   - Executable axiom suite proves 1D snap-Y non-associativity (`(-3+5)+|4 ≠ -3+(5+|4)`), `μ_3` Eisenstein closure, and `(b, d, u)` neutrality.
