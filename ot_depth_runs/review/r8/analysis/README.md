# R8 analysis and referee-pass checks (2026-12-09)

Scripts and captured outputs behind the R8 section of the paper and the
no-GPU checks added in the same revision. Location: `ot_depth_runs/review/r8/analysis/` (branch `r8-llama`).

All scripts read run outputs only. `<R8>` is the directory that contains
`runs/r8/`, `review/r8/` and `logs/`: in this repository, `ot_depth_runs/`
(the contents of `r8_results.tgz`, sha256 `50246cf7…0458c`, committed
unpacked; the empty `locked/` directories and the `.pt` files are not
included).

| Script | Input | Supports |
|---|---|---|
| `r8_meta_check.py <R8>` | run_meta, summaries, preflight | Timeline, code and plan hashes, checks V0–V5, D (Appendix "R8") |
| `r8_independent_check.py <R8>` | summaries, per-batch arrays | Independent recomputation of P1, S1–S3 (Section "Llama-3.2-1B…", Table of R8) |
| `r8_claims_check.py <R8>` | summaries, OOS | Individual statements: 840 cells, no reduction at γ ≥ 0.1, latency term, table entries |
| `r8_diagnostics_check.py <R8>` | summaries, OT-DUS diagnostics | Determinism across jobs; solver stops; effective sources; norm ratios (diagnostics table) |
| `verify_r8_table.py <main.tex> <R8>` | paper source, outputs | Every number of the R8 table against the data |
| `make_r8_figure.py <R8> <out.pdf>` | summaries | Figure `figs/r8_positions.pdf` |
| `dependence_sensitivity.py <r1b final.json> <oos_per_batch.npz>` | R1b, R8 OOS | Autocorrelation and block bootstrap (Appendix "Statistical procedures") |

The cross-pool check of the barycenter on GPT-2 Large and the R5 paired
contrasts do not use R8 data; they are in `../../stats/`
(`cross_pool_transfer.py`, `r5_paired_contrasts.py`, branch
`reruns-2026-11`). `dependence_sensitivity.py` also reads R1b's
`runs/r1b_final/final.json` from `review/r4b_r1b/r4b_r1b_results.tgz` on
that branch.

`outputs/` holds the text output of each script as run on 2026-12-09 and the
figure. Bootstrap intervals use 10,000 resamples with fixed seeds; values
can differ in the last digit from those written by the run code, which uses
its own seeds.

Checked on 2026-12-10 on a fresh copy of `r8-llama` (commit `e20568c`) with
the results and this directory added: the outputs of `r8_meta_check.py`,
`r8_independent_check.py`, `r8_claims_check.py`, `verify_r8_table.py`
(TABLE OK) and `dependence_sensitivity.py` are reproduced exactly;
`r8_diagnostics_check.py` differs only by two NumPy warnings on stderr; and
`make_r8_figure.py` regenerates the figure.
