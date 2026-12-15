# Corrections of 15 December 2026

An external review of the manuscript (14 December 2026) led to corrections of
the paper: wording that claimed more than the data show, numbers given without
their uncertainty, and a few numbers that were wrong. This folder recomputes
every new number of the corrected paper from the files of this repository.

| Script | Reads | Checks |
|---|---|---|
| `verify_paper_review1214.py <repository root> [<main.tex>] [--out <facts.json>]` | files of this repository only; `review/r2/r2_results.tgz`, `review/r345/r345_results.tgz` and `review/r4b_r1b/r4b_r1b_results.tgz` are unpacked into a temporary directory | each new number against the files; with the paper source (not in this repository), each statement against the recomputed value |

`outputs/` holds the output as run on 2026-12-15: `review1214_facts.json`
(the recomputed values) and `verify_paper_review1214.txt` (27 checks, all
passing). CPU only, a few seconds.

What is recomputed:

| Paper | Value | From |
|---|---|---|
| Section 4.2, Figure 3, Appendix G | Price of compute under the fit of Hoffmann et al. (2022): 0.11-0.16 % of L0, m = 0.12-0.17; J four to six times (Kaplan) and six to twelve times (Hoffmann) steeper | GPT-2 Large configuration; L0 of R1 and R1b |
| Section 4.2, Appendix G | Out-of-sample break-even multiplier 0.19, CI95 [0.08, 0.34] (first batch; 10,000 resamples of the batches, seed 0), below the rate of Kaplan with probability 0.72; 0.13 [0.03, 0.26] with KL and D_rep on every batch | `runs/r9/r1b_kl/`, `review/r9/analysis/outputs/r1b_kl_facts.json` |
| Section 7, conclusion | R8: simultaneous 95 % lower bounds (max-t over all cells) no lower than -5.2e-4 nats (-0.022 %; -0.027 % on Pile text); the confirmed copy is 18 % of delta | `runs/r8/` |
| Appendix B | R8 has 750 + 15 x 6 = 840 cells; the six added gates | `review/r8/results/r8_cells.csv` |
| Appendix E | Fused projections within 3.4e-4 of half the next block; the solver stops at the first iteration | `runs/r8/fwe_sel_otdus/otdus_diagnostics.json` |
| Section 6, Appendices D.10, G | Exact one-sided Kendall p: 0.978, 0.997, 0.090 | `figures/data/trajectory.csv` (see `ERRATA.md`, 2026-12-15) |
| Table 2, Section 6 | Pythia on pool D: at most 0.0014 % of L0 | `review/r4b_r1b/r4b_r1b_results.tgz` |
| Section 5, Appendix D.6 | 529 distinct Pythia cells on the full grid, all raising the loss at gamma = 1 | `review/r345/r345_results.tgz`, `review/r4b_r1b/r4b_r1b_results.tgz` |
| Section 6, Appendix D.8 | GPT-2 Large on H at gamma = 0.1: 16 positions pointwise, 13 after max-t; 106 of 350 cells (p_global 0.0004) | `review/r4b_r1b/r4b_r1b_results.tgz` |
| Section 4, Appendices D.4, G | E6 power (0.998, 0.989; 0.947 x 0.808, 0.887 x 0.729), thresholds, KL and drift at gamma = 1, E6b composition | `review/stats/power_sim_e6a.json`, `otbli/results/` |
| Appendices D.2, D.3, Table 10 | Documents behind the evaluated tokens of pools A, D, E: 176, 88, 177 | `review/r9/analysis/outputs/pool_tokens_facts.json` |
| Appendix H, Table 21 | Positions of pools C, D, E, G in the stream | `pools/manifest.json` |
| Table 8 | The random seeds | `otbli/results/gpt2_baseline_comparison/` |
| Table 6 | C_eff with every term relative to the base model: 0.0258 | GPT-2 Large configuration; `runs/r2_latency/` in `review/r2/r2_results.tgz` |
| Appendix I | Revisions recorded at run time (R8, R9) | `pools_r8/manifest.json`, `review/r9/README.md` |

Not recomputed here: the numbers quoted from other papers (Cao et al.,
Table 6; Eyal et al.; the training-free looping papers), which were checked
against those papers.
