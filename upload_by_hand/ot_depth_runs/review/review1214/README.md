# Numbers of the paper that this repository recomputes

Written after an external review of the manuscript (14 December 2026) and kept
in step with the paper since. The script recomputes, from the files of this
repository, the numbers of the paper listed below: the price of compute,
Llama-3.2-1B, Pythia and the held-out pools, the power of the accuracy test and
the pools.

| Script | Reads | Checks |
|---|---|---|
| `verify_paper_review1214.py <repository root> [<main.tex>] [--out <facts.json>]` | files of this repository only; `review/r2/r2_results.tgz`, `review/r345/r345_results.tgz` and `review/r4b_r1b/r4b_r1b_results.tgz` are unpacked into a temporary directory; `C_eff` from `results/ceff.csv` | each number against the files; with the paper source (not in this repository), each statement against the recomputed value |

`outputs/` holds the output for the paper of 25 December 2026, whose section and
table numbers are used below:
`review1214_facts.json` (the recomputed values) and
`verify_paper_review1214.txt` (25 checks, all passing). CPU only, about a
minute.

What is recomputed:

| Paper | Value | From |
|---|---|---|
| Section 4.6, Appendix C.3 | Price of compute under the fit of Hoffmann et al. (2022): 0.11-0.16 % of L0, m = 0.09-0.13; J six times (Kaplan) and 8 to 11.5 times (Hoffmann) steeper | GPT-2 Large configuration; L0 of R1 and R1b |
| Section 4.6, Appendix C.3 | Out-of-sample break-even multiplier 0.14, CI95 [0.06, 0.25] (first batch; 10,000 resamples of the batches, seed 0), below the rate of Kaplan with probability 0.72; 0.10 [0.02, 0.19] with KL and D_rep on every batch | `runs/r9/r1b_kl/`, `review/r9/analysis/outputs/r1b_kl_facts.json` |
| Appendix B.2, Table 6 | GPT-2 Large, `copy_next` at 34: latency 2.68 %, C_eff 0.0253 | GPT-2 Large configuration; `runs/r2_latency/` in `review/r2/r2_results.tgz` |
| Sections 4.7 and 7 | R8: simultaneous 95 % lower bounds (max-t over all cells) no lower than -5.2e-4 nats (-0.022 %; -0.027 % on Pile text); the confirmed copy is 18 % of delta | `runs/r8/` |
| Appendix B.4 | R8 has 750 + 15 x 6 = 840 cells; the six added gates | `review/r8/results/r8_cells.csv` |
| Appendix E | Fused projections within 3.4e-4 of half the next block, relative to the norm of the whole next block (7e-4 relative to its half); the solver stops at the first iteration | `runs/r8/fwe_sel_otdus/otdus_diagnostics.json` |
| Section 4.5, Appendix D.11 | Exact one-sided Kendall p: 0.978, 0.997, 0.090 | `figures/data/trajectory.csv` |
| Section 4.5 | Pythia on pool D: at most 0.0014 % of L0 | `review/r4b_r1b/r4b_r1b_results.tgz` |
| Section 4.3 | 529 distinct Pythia cells on the full grid, all raising the loss at gamma = 1 | `review/r345/r345_results.tgz`, `review/r4b_r1b/r4b_r1b_results.tgz` |
| Appendix D.10 | GPT-2 Large on H at gamma = 0.1: 16 positions pointwise, 13 after max-t; 106 of 350 cells (p_global 0.0004) | `review/r4b_r1b/r4b_r1b_results.tgz` |
| Appendix F.4 | E6 power (0.998, 0.989; 0.947 x 0.808, 0.887 x 0.729), thresholds, KL and drift at gamma = 1, E6b composition | `review/stats/power_sim_e6a.json`, `otbli/results/` |
| Appendix D.4 | Documents behind the evaluated tokens of pools A, D, E: 176, 88, 177 | `review/r9/analysis/outputs/pool_tokens_facts.json` |
| Appendix G.1 | Positions of pools C, D, E, G in the stream | `pools/manifest.json` |
| Appendix F.3 | The random seeds | `otbli/results/gpt2_baseline_comparison/` |
| Appendix H | Revisions recorded at run time (R8, R9) | `pools_r8/manifest.json`, `review/r9/README.md` |

Not recomputed here: the numbers quoted from other papers (Cao et al.,
Table 6; Eyal et al.; the training-free looping papers), which were checked
against those papers.
