# Ten screens, every construction

Written by `make_results.py`. Every number is the loss reduction in percent of the base loss (a negative number is a loss increase). In sample: the largest reduction over all positions and gates within the KL and drift tolerances, with its (position, gamma). Confirmation: the same cell, evaluated once on another pool. &dagger;: the 95% interval includes zero. No cell is retained: J > 0 in all of them.

## The two computations of the barycenter

| screen | confirmation pool | exact, in sample | exact, confirmation | Sinkhorn, in sample | Sinkhorn, confirmation |
| --- | --- | --- | --- | --- | --- |
| gpt2-large_A | C_final | 0.52&dagger; (34, 1) | 0.22&dagger; | 0.15 (11, 0.2) | 0.13 |
| gpt2-large_D | C_final | 0.28 (16, 0.5) | 0.13 | 0.35 (16, 0.5) | 0.081&dagger; |
| gpt2-large_E | C_final | 0.18 (18, 0.5) | 0.13 | 0.13 (11, 0.2) | 0.13 |
| gpt2-large_H | H_conf | 0.18 (18, 0.5) | 0.095 | 0.13 (34, 0.5) | 0.19 |
| pythia-410m_A | C_final | 0.092 (5, 0.1) | -0.029 | 0.070 (5, 0.1) | -0.041 |
| pythia-1b_A | C_final | 0.036 (5, 0.1) | -0.0091 | 0.17 (2, 0.2) | -0.16 |
| pythia-1.4b_A | C_final | 0.030 (1, 0.2) | -0.048 | 0.37 (2, 0.2) | -0.17 |
| pythia-2.8b_A | C_final | 0.11 (1, 0.2) | -0.047 | 0.14 (1, 0.5) | -0.27 |
| llama-3.2-1b_FWE | L_conf | 0.0024 (7, 0.03) | 0.0017&dagger; | 0.00034&dagger; (12, 0.01) | 0.00021&dagger; |
| llama-3.2-1b_H | H_conf | 0.0035 (6, 0.03) | 0.00020&dagger; | 0.0035 (8, 0.03) | 0.0011&dagger; |

## The constructions

Matched: the better in sample of the two barycenters. OT-DUS: the better in sample of its two variants.

| screen | matched, in sample | naive, in sample | copy_next, in sample | OT-DUS, in sample | matched, confirmation | naive, confirmation | copy_next, confirmation | OT-DUS, confirmation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2-large_A | 0.52&dagger; (34, 1) | 0.17 (16, 0.2) | 1.26 (34, 0.5) | -- | 0.22&dagger; | 0.16 | 0.73 | -- |
| gpt2-large_D | 0.35 (16, 0.5) | 0.42 (16, 0.5) | 0.79 (34, 0.2) | -- | 0.081&dagger; | 0.14 | 0.47 | -- |
| gpt2-large_E | 0.18 (18, 0.5) | 0.12 (16, 0.2) | 0.34 (34, 0.2) | -- | 0.13 | 0.16 | 0.47 | -- |
| gpt2-large_H | 0.18 (18, 0.5) | 0.16 (16, 0.2) | 0.23 (34, 0.2) | -- | 0.095 | 0.11 | 0.35 | -- |
| pythia-410m_A | 0.092 (5, 0.1) | 0.043 (5, 0.1) | 0.024 (5, 0.03) | -- | -0.029 | -0.027 | -0.0026&dagger; | -- |
| pythia-1b_A | 0.17 (2, 0.2) | 0.014&dagger; (5, 0.1) | 0.026 (5, 0.1) | -- | -0.16 | -0.032 | -0.0074&dagger; | -- |
| pythia-1.4b_A | 0.37 (2, 0.2) | 0.016 (4, 0.1) | 0.040 (3, 0.1) | -- | -0.17 | -0.019 | -0.030 | -- |
| pythia-2.8b_A | 0.14 (1, 0.5) | 0.055 (4, 0.2) | 0.048 (2, 0.1) | -- | -0.27 | -0.066 | -0.034 | -- |
| llama-3.2-1b_FWE | 0.0024 (7, 0.03) | 0.00049&dagger; (14, 0.01) | 0.0061 (7, 0.03) | 0.00089 (12, 0.03) | 0.0017&dagger; | 0.00006&dagger; | 0.0075 | 0.00041&dagger; |
| llama-3.2-1b_H | 0.0035 (6, 0.03) | 0.0035 (8, 0.03) | 0.011 (5, 0.03) | 0.0055 (6, 0.1) | 0.00020&dagger; | -0.00018&dagger; | -0.0013&dagger; | 0.0032&dagger; |

## The best cell of every construction on the confirmation pool

| screen | construction | cell | in sample | confirmation [95% interval] | J | shortfall |
| --- | --- | --- | --- | --- | --- | --- |
| gpt2-large_A | hard_ot | (34, 1) | 0.52&dagger; | 0.22 [-0.35, 1.20] | +0.0475 | 23.0x |
| gpt2-large_A | barycenter | (11, 0.2) | 0.15 | 0.13 [0.049, 0.24] | +0.0145 | 12.3x |
| gpt2-large_A | naive | (16, 0.2) | 0.17 | 0.16 [0.098, 0.24] | +0.0158 | 10.9x |
| gpt2-large_A | copy_next | (34, 0.5) | 1.26 | 0.73 [0.043, 1.97] | +0.0312 | 5.3x |
| gpt2-large_D | hard_ot | (16, 0.5) | 0.28 | 0.13 [0.050, 0.23] | +0.0242 | 19.4x |
| gpt2-large_D | barycenter | (16, 0.5) | 0.35 | 0.081 [-0.019, 0.20] | +0.0355 | 44.6x |
| gpt2-large_D | naive | (16, 0.5) | 0.42 | 0.14 [0.015, 0.29] | +0.0384 | 28.1x |
| gpt2-large_D | copy_next | (34, 0.2) | 0.79 | 0.47 [0.24, 0.82] | +0.0121 | 3.6x |
| gpt2-large_E | hard_ot | (18, 0.5) | 0.18 | 0.13 [0.061, 0.21] | +0.0226 | 18.4x |
| gpt2-large_E | barycenter | (11, 0.2) | 0.13 | 0.13 [0.051, 0.24] | +0.0145 | 12.3x |
| gpt2-large_E | naive | (16, 0.2) | 0.12 | 0.16 [0.099, 0.24] | +0.0158 | 10.9x |
| gpt2-large_E | copy_next | (34, 0.2) | 0.34 | 0.47 [0.24, 0.82] | +0.0121 | 3.6x |
| gpt2-large_H | hard_ot | (18, 0.5) | 0.18 | 0.095 [0.045, 0.15] | +0.0235 | 25.8x |
| gpt2-large_H | barycenter | (34, 0.5) | 0.13 | 0.19 [0.12, 0.27] | +0.0233 | 13.2x |
| gpt2-large_H | naive | (16, 0.2) | 0.16 | 0.11 [0.067, 0.15] | +0.0162 | 16.0x |
| gpt2-large_H | copy_next | (34, 0.2) | 0.23 | 0.35 [0.25, 0.46] | +0.0151 | 5.3x |
| pythia-410m_A | hard_ot | (5, 0.1) | 0.092 | -0.029 [-0.037, -0.021] | +0.0196 | -- |
| pythia-410m_A | barycenter | (5, 0.1) | 0.070 | -0.041 [-0.050, -0.032] | +0.0202 | -- |
| pythia-410m_A | naive | (5, 0.1) | 0.043 | -0.027 [-0.034, -0.019] | +0.0186 | -- |
| pythia-410m_A | copy_next | (5, 0.03) | 0.024 | -0.0026 [-0.0055, 0.00015] | +0.0168 | -- |
| pythia-1b_A | hard_ot | (5, 0.1) | 0.036 | -0.0091 [-0.019, -0.00046] | +0.0258 | -- |
| pythia-1b_A | barycenter | (2, 0.2) | 0.17 | -0.16 [-0.22, -0.13] | +0.0478 | -- |
| pythia-1b_A | naive | (5, 0.1) | 0.014&dagger; | -0.032 [-0.044, -0.022] | +0.0263 | -- |
| pythia-1b_A | copy_next | (5, 0.1) | 0.026 | -0.0074 [-0.026, 0.0063] | +0.0268 | -- |
| pythia-1.4b_A | hard_ot | (1, 0.2) | 0.030 | -0.048 [-0.063, -0.034] | +0.0220 | -- |
| pythia-1.4b_A | barycenter | (2, 0.2) | 0.37 | -0.17 [-0.19, -0.15] | +0.0320 | -- |
| pythia-1.4b_A | naive | (4, 0.1) | 0.016 | -0.019 [-0.026, -0.013] | +0.0187 | -- |
| pythia-1.4b_A | copy_next | (3, 0.1) | 0.040 | -0.030 [-0.039, -0.022] | +0.0209 | -- |
| pythia-2.8b_A | hard_ot | (1, 0.2) | 0.11 | -0.047 [-0.060, -0.035] | +0.0210 | -- |
| pythia-2.8b_A | barycenter | (1, 0.5) | 0.14 | -0.27 [-0.31, -0.24] | +0.0480 | -- |
| pythia-2.8b_A | naive | (4, 0.2) | 0.055 | -0.066 [-0.080, -0.054] | +0.0183 | -- |
| pythia-2.8b_A | copy_next | (2, 0.1) | 0.048 | -0.034 [-0.043, -0.027] | +0.0170 | -- |
| llama-3.2-1b_FWE | hard_ot | (7, 0.03) | 0.0024 | 0.0017 [-0.00040, 0.0038] | +0.0243 | 1,388x |
| llama-3.2-1b_FWE | barycenter | (12, 0.01) | 0.00034&dagger; | 0.00021 [-0.00026, 0.00065] | +0.0242 | 11,378x |
| llama-3.2-1b_FWE | naive | (14, 0.01) | 0.00049&dagger; | 0.00006 [-0.00052, 0.00065] | +0.0242 | 39,214x |
| llama-3.2-1b_FWE | copy_next | (7, 0.03) | 0.0061 | 0.0075 [0.0036, 0.011] | +0.0245 | 327x |
| llama-3.2-1b_FWE | otdus_released | (6, 0.03) | 0.00038&dagger; | 0.00016 [-0.00076, 0.0011] | +0.0242 | 14,668x |
| llama-3.2-1b_FWE | otdus_aligned | (12, 0.03) | 0.00089 | 0.00041 [-0.00035, 0.0012] | +0.0242 | 5,872x |
| llama-3.2-1b_H | hard_ot | (6, 0.03) | 0.0035 | 0.00020 [-0.0024, 0.0028] | +0.0243 | 12,201x |
| llama-3.2-1b_H | barycenter | (8, 0.03) | 0.0035 | 0.0011 [-0.00057, 0.0029] | +0.0242 | 2,114x |
| llama-3.2-1b_H | naive | (8, 0.03) | 0.0035 | -0.00018 [-0.0020, 0.0017] | +0.0243 | -- |
| llama-3.2-1b_H | copy_next | (5, 0.03) | 0.011 | -0.0013 [-0.0070, 0.0041] | +0.0246 | -- |
| llama-3.2-1b_H | otdus_released | (11, 0.1) | 0.0040&dagger; | -0.0027 [-0.0049, -0.00032] | +0.0244 | -- |
| llama-3.2-1b_H | otdus_aligned | (6, 0.1) | 0.0055 | 0.0032 [-0.00027, 0.0067] | +0.0245 | 761x |

Of the 44 cells, 15 lower the loss on the confirmation pool (interval below zero), 15 raise it and 14 have an interval that includes zero; 39 are smaller than in sample. J lies between +0.0121 and +0.0480.

## Pairs of best cells that differ

Paired on the same batches of the confirmation pool. A pair meets the criterion if its paired 95% confidence interval excludes zero and the absolute mean difference is at least 0.001 nats (23 of 78 pairs). All pairs are in `pairs.csv`.

| screen | better | worse | by, % of L0 |
| --- | --- | --- | --- |
| gpt2-large_A | copy_next | hard_ot | 0.51 |
| gpt2-large_D | hard_ot | barycenter | 0.050 |
| gpt2-large_D | copy_next | hard_ot | 0.33 |
| gpt2-large_D | naive | barycenter | 0.060 |
| gpt2-large_D | copy_next | barycenter | 0.38 |
| gpt2-large_D | copy_next | naive | 0.32 |
| gpt2-large_E | copy_next | hard_ot | 0.34 |
| gpt2-large_E | copy_next | barycenter | 0.34 |
| gpt2-large_E | copy_next | naive | 0.31 |
| gpt2-large_H | barycenter | hard_ot | 0.095 |
| gpt2-large_H | copy_next | hard_ot | 0.26 |
| gpt2-large_H | barycenter | naive | 0.082 |
| gpt2-large_H | copy_next | barycenter | 0.16 |
| gpt2-large_H | copy_next | naive | 0.24 |
| pythia-1b_A | hard_ot | barycenter | 0.15 |
| pythia-1b_A | naive | barycenter | 0.13 |
| pythia-1b_A | copy_next | barycenter | 0.16 |
| pythia-1.4b_A | hard_ot | barycenter | 0.12 |
| pythia-1.4b_A | naive | barycenter | 0.15 |
| pythia-1.4b_A | copy_next | barycenter | 0.14 |
| pythia-2.8b_A | hard_ot | barycenter | 0.22 |
| pythia-2.8b_A | naive | barycenter | 0.21 |
| pythia-2.8b_A | copy_next | barycenter | 0.24 |
