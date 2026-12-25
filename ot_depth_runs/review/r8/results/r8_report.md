# R8 results: Llama-3.2-1B, training-free gated insertion

Generated 2026-12-25 14:36 UTC by review/r8/analyze_r8.py. J constants: otbli.config.GateConfig. Plan: review/r8/PLAN.md.

## Verdicts (PLAN.md Section 7)

- NULL REPLICATES: no arm retains a gate under J on the selection pool (screen and refinement).
- S2 (primary contrast, confirmation pool): otdus_aligned vs otdus_released: no material difference (mean difference -5.07e-07 nats, 95% CI [-3.22e-05, +3.19e-05]).
- S2 (primary contrast, confirmation pool): barycenter vs otdus_released: no material difference (mean difference -1.13e-06 nats, 95% CI [-2.32e-05, +2.02e-05]).
- S2 (primary contrast, confirmation pool): copy_next vs otdus_released: no material difference (mean difference -1.75e-04 nats, 95% CI [-2.74e-04, -7.82e-05]).

## Inputs

| pool | arm | pool sha256 | L0 | revision | plan sha256 | git |
|---|---|---|---|---|---|---|
| fwe_sel | otdus_released | 9484d0e485e7 | 2.37838 | 4e20de362430 | 13ea9b1ff4f1 | None |
| fwe_sel | otdus_aligned | 9484d0e485e7 | 2.37838 | 4e20de362430 | 13ea9b1ff4f1 | None |
| fwe_sel | barycenter | 9484d0e485e7 | 2.37838 | 4e20de362430 | 13ea9b1ff4f1 | None |
| fwe_sel | naive | 9484d0e485e7 | 2.37838 | 4e20de362430 | 13ea9b1ff4f1 | None |
| fwe_sel | copy_next | 9484d0e485e7 | 2.37838 | 4e20de362430 | 13ea9b1ff4f1 | None |
| pile_H_sel | otdus_released | 49cfa7352d9d | 2.52443 | 4e20de362430 | 13ea9b1ff4f1 | None |
| pile_H_sel | otdus_aligned | 49cfa7352d9d | 2.52443 | 4e20de362430 | 13ea9b1ff4f1 | None |
| pile_H_sel | barycenter | 49cfa7352d9d | 2.52443 | 4e20de362430 | 13ea9b1ff4f1 | None |
| pile_H_sel | naive | 49cfa7352d9d | 2.52443 | 4e20de362430 | 13ea9b1ff4f1 | None |
| pile_H_sel | copy_next | 49cfa7352d9d | 2.52443 | 4e20de362430 | 13ea9b1ff4f1 | None |

## V6. L0 agreement across jobs

- fwe_sel: L0 = 2.378382, spread over 5 arm summaries 0.0e+00 (OK)
- pile_H_sel: L0 = 2.524430, spread over 5 arm summaries 0.0e+00 (OK)

## Checks (preflight)

Passed: **True**; forward pass 0.530 s.

| check | ok |
|---|---|
| V0_config | True |
| V0_tokenizer_eos | True |
| V1_otdus_released | True |
| D_otdus_released_rebuild_identical | True |
| V1_otdus_aligned | True |
| D_otdus_aligned_rebuild_identical | True |
| V1_barycenter | True |
| D_barycenter_rebuild_identical | True |
| V1_naive | True |
| D_naive_rebuild_identical | True |
| V1_copy_next | True |
| D_copy_next_rebuild_identical | True |
| V2_otdus_zero_identity_all_positions | True |
| V3_blocks_restored | True |
| V5_diagnostics_recorded | True |
| V4_gauge_fix_function_preserving | True |
| V5b_cpu_vs_gpu | True (worst relative difference 3.8e-07) |

## Primary pool: fwe_sel

### P1. Gates retained under J

| arm | positions | retained (screen) | retained (refine) | min J over constrained γ>0 | at (i, γ) | cost term λ_eff·C_eff/ε_eff |
|---|---|---|---|---|---|---|
| otdus_released | 15 | 0 | 0 | +0.0241 | (6, 0.003) | 0.0241 |
| otdus_aligned | 15 | 0 | 0 | +0.0241 | (12, 0.003) | 0.0241 |
| barycenter | 15 | 0 | 0 | +0.0241 | (12, 0.003) | 0.0241 |
| naive | 15 | 0 | 0 | +0.0241 | (14, 0.001) | 0.0241 |
| copy_next | 15 | 0 | 0 | +0.0241 | (7, 0.003) | 0.0241 |

### S1. Best constrained loss-only cell (selection pool)

| arm | (i, γ) | ΔL (nats) | ΔL/L0 | 95% CI | shortfall | best in top half (i, γ, ΔL/L0) |
|---|---|---|---|---|---|---|
| otdus_released | (6, 0.03) | -8.998e-06 | -0.000% | [-3.826e-05, +1.872e-05] | 6390.3× | i=14, γ=0.01, -0.000% |
| otdus_aligned | (12, 0.05) | -2.392e-05 | -0.001% | [-5.606e-05, +6.617e-06] | 2410.0× | i=12, γ=0.05, -0.001% |
| barycenter | (12, 0.01) | -8.006e-06 | -0.000% | [-1.996e-05, +4.559e-06] | 7177.4× | i=12, γ=0.01, -0.000% |
| naive | (14, 0.01) | -1.175e-05 | -0.000% | [-3.366e-05, +6.581e-06] | 4894.5× | i=14, γ=0.01, -0.000% |
| copy_next | (7, 0.03) | -1.452e-04 | -0.006% | [-2.524e-04, -2.958e-05] | 403.2× | i=7, γ=0.03, -0.006% |

### S3. Full strength (γ = 1)

| arm | mean ΔL/L0 (all) | mean ΔL/L0 (top half) | positions with ΔL<0 | best | worst | median KL | constrained cells |
|---|---|---|---|---|---|---|---|
| otdus_released | +0.94% | +0.53% | 0/15 | +0.25% | +3.97% | 0.0103 | 14 |
| otdus_aligned | +1.25% | +1.29% | 0/15 | +0.27% | +6.96% | 0.0123 | 12 |
| barycenter | +3.03% | +2.14% | 0/15 | +1.42% | +7.12% | 0.0551 | 6 |
| naive | +5.66% | +2.72% | 0/15 | +1.79% | +32.95% | 0.072 | 2 |
| copy_next | +15.45% | +25.18% | 0/15 | +2.72% | +163.89% | 0.109 | 0 |

## Exploratory pool (no confirmation): pile_H_sel

### P1. Gates retained under J

| arm | positions | retained (screen) | retained (refine) | min J over constrained γ>0 | at (i, γ) | cost term λ_eff·C_eff/ε_eff |
|---|---|---|---|---|---|---|
| otdus_released | 15 | 0 | 0 | +0.0241 | (11, 0.01) | 0.0241 |
| otdus_aligned | 15 | 0 | 0 | +0.0241 | (6, 0.01) | 0.0241 |
| barycenter | 15 | 0 | 0 | +0.0241 | (8, 0.01) | 0.0241 |
| naive | 15 | 0 | 0 | +0.0241 | (8, 0.003) | 0.0241 |
| copy_next | 15 | 0 | 0 | +0.0241 | (5, 0.003) | 0.0241 |

### S1. Best constrained loss-only cell (selection pool)

| arm | (i, γ) | ΔL (nats) | ΔL/L0 | 95% CI | shortfall | best in top half (i, γ, ΔL/L0) |
|---|---|---|---|---|---|---|
| otdus_released | (11, 0.1) | -1.014e-04 | -0.004% | [-2.214e-04, +2.069e-05] | 607.2× | i=11, γ=0.1, -0.004% |
| otdus_aligned | (6, 0.1) | -1.393e-04 | -0.006% | [-2.612e-04, -1.937e-05] | 443.6× | i=11, γ=0.1, -0.004% |
| barycenter | (8, 0.03) | -8.742e-05 | -0.003% | [-1.528e-04, -2.389e-05] | 700.0× | i=8, γ=0.03, -0.003% |
| naive | (8, 0.03) | -8.794e-05 | -0.003% | [-1.696e-04, -1.173e-05] | 696.8× | i=8, γ=0.03, -0.003% |
| copy_next | (5, 0.03) | -2.764e-04 | -0.011% | [-4.484e-04, -1.301e-04] | 224.4× | i=7, γ=0.03, -0.009% |

### S3. Full strength (γ = 1)

| arm | mean ΔL/L0 (all) | mean ΔL/L0 (top half) | positions with ΔL<0 | best | worst | median KL | constrained cells |
|---|---|---|---|---|---|---|---|
| otdus_released | +0.79% | +0.53% | 0/15 | +0.19% | +3.21% | 0.012 | 13 |
| otdus_aligned | +1.13% | +1.16% | 0/15 | +0.24% | +5.61% | 0.0132 | 12 |
| barycenter | +2.95% | +2.23% | 0/15 | +1.55% | +7.00% | 0.0583 | 5 |
| naive | +5.14% | +2.82% | 0/15 | +2.07% | +25.75% | 0.0671 | 3 |
| copy_next | +15.93% | +25.30% | 0/15 | +3.27% | +159.80% | 0.129 | 0 |

## S2. Out-of-sample: fwe_conf (40 batches, L0 = 2.38314)

| arm | locked (i, γ) | ΔL_conf | ΔL/L0 | 95% CI | p (one-sided) | KL | feasible | J retains on conf | ΔL at γ=1 |
|---|---|---|---|---|---|---|---|---|---|
| otdus_released | (6, 0.03) | -3.928e-06 | -0.000% | [-2.579e-05, +1.844e-05] | 0.367 | 8.67e-06 | True | False | +7.629e-03 |
| otdus_aligned | (12, 0.05) | -4.435e-06 | -0.000% | [-3.543e-05, +2.598e-05] | 0.388 | 2.77e-05 | True | False | +9.734e-03 |
| barycenter | (12, 0.01) | -5.060e-06 | -0.000% | [-1.564e-05, +5.782e-06] | 0.186 | 3.97e-06 | True | False | +3.469e-02 |
| naive | (14, 0.01) | -1.469e-06 | -0.000% | [-1.600e-05, +1.253e-05] | 0.42 | 1.04e-05 | True | False | +9.567e-02 |
| copy_next | (7, 0.03) | -1.794e-04 | -0.008% | [-2.757e-04, -8.557e-05] | 0.000324 | 2.13e-04 | True | False | +7.234e-02 |

Paired differences (first − second; negative = first lower loss); 10,000 resamples over batches; δ = 0.001 nats.

| first | second | mean (nats) | ΔL/L0 | 95% CI | verdict | primary |
|---|---|---|---|---|---|---|
| otdus_aligned | otdus_released | -5.066e-07 | -0.000% | [-3.223e-05, +3.190e-05] | no material difference | yes |
| barycenter | otdus_released | -1.132e-06 | -0.000% | [-2.319e-05, +2.018e-05] | no material difference | yes |
| otdus_released | naive | -2.459e-06 | -0.000% | [-2.918e-05, +2.410e-05] | no material difference |  |
| copy_next | otdus_released | -1.755e-04 | -0.007% | [-2.742e-04, -7.825e-05] | no material difference | yes |
| otdus_aligned | barycenter | +6.258e-07 | +0.000% | [-2.369e-05, +2.398e-05] | no material difference |  |
| otdus_aligned | naive | -2.965e-06 | -0.000% | [-3.663e-05, +3.317e-05] | no material difference |  |
| otdus_aligned | copy_next | +1.750e-04 | +0.007% | [+8.239e-05, +2.708e-04] | no material difference |  |
| barycenter | naive | -3.591e-06 | -0.000% | [-2.199e-05, +1.597e-05] | no material difference |  |
| barycenter | copy_next | +1.743e-04 | +0.007% | [+8.106e-05, +2.691e-04] | no material difference |  |
| naive | copy_next | +1.779e-04 | +0.007% | [+8.670e-05, +2.739e-04] | no material difference |  |

## S4. OT-DUS plan diagnostics (all positions)

| plan | n | median iterations | numerical-error stops | not converged | median max column-marginal dev | median kernel underflow | median effective sources |
|---|---|---|---|---|---|---|---|
| mlp.down_proj.weight|shared | 15 | 10 | 2 | 0 | 2.38e-07 | 0.00e+00 | 1963.0 |
| mlp.gate_proj.weight|aligned | 15 | 10 | 2 | 0 | 3.58e-07 | 0.00e+00 | 8191.7 |
| mlp.gate_proj.weight|released | 15 | 10 | 2 | 0 | 5.96e-06 | 0.00e+00 | 8192.0 |
| mlp.up_proj.weight|aligned | 15 | 10 | 2 | 0 | 3.58e-07 | 0.00e+00 | 8191.8 |
| mlp.up_proj.weight|released | 15 | 0 | 2 | 0 | 6.74e-06 | 0.00e+00 | 8192.0 |
| self_attn.k_proj.weight|shared | 15 | 120 | 0 | 5 | 2.38e-07 | 0.00e+00 | 168.9 |
| self_attn.o_proj.weight|shared | 15 | 20 | 0 | 0 | 2.38e-07 | 0.00e+00 | 1980.4 |
| self_attn.q_proj.weight|shared | 15 | 40 | 0 | 0 | 3.58e-07 | 0.00e+00 | 1087.0 |
| self_attn.v_proj.weight|shared | 15 | 9999 | 0 | 8 | 2.38e-07 | 0.00e+00 | 494.3 |

Identity-fallback columns in the aligned variant (zero-mass plan columns), all positions and tensors: 9.

| tensor | variant | median ‖aligned W1‖/‖W1‖ | median ‖fused‖/‖W2‖ | median cos(fused, W2) |
|---|---|---|---|---|
| input_layernorm.weight | aligned | nan | 0.987 | 0.999 |
| input_layernorm.weight | released | nan | 0.987 | 0.999 |
| mlp.down_proj.weight | aligned | 0.0413 | 0.501 | 0.999 |
| mlp.down_proj.weight | released | 1.6e-05 | 0.500 | 1.000 |
| mlp.gate_proj.weight | aligned | 0.00444 | 0.500 | 1.000 |
| mlp.gate_proj.weight | released | 2.64e-10 | 0.500 | 1.000 |
| mlp.up_proj.weight | aligned | 0.000224 | 0.500 | 1.000 |
| mlp.up_proj.weight | released | 8.46e-12 | 0.500 | 1.000 |
| post_attention_layernorm.weight | aligned | 0.995 | 0.976 | 1.000 |
| post_attention_layernorm.weight | released | 0.5 | 0.738 | 1.000 |
| self_attn.k_proj.weight | aligned | 0.221 | 0.542 | 0.980 |
| self_attn.k_proj.weight | released | 0.000431 | 0.500 | 1.000 |
| self_attn.o_proj.weight | aligned | 0.047 | 0.503 | 0.999 |
| self_attn.o_proj.weight | released | 2.3e-05 | 0.500 | 1.000 |
| self_attn.q_proj.weight | aligned | 0.148 | 0.523 | 0.991 |
| self_attn.q_proj.weight | released | 7.23e-05 | 0.500 | 1.000 |
| self_attn.v_proj.weight | aligned | 0.0462 | 0.503 | 0.999 |
| self_attn.v_proj.weight | released | 9.02e-05 | 0.500 | 1.000 |

