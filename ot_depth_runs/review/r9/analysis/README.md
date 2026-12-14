# R9, item 1: analysis (2026-12-15)

Scripts and captured outputs behind the paper's appendix section "The
barycenter as run: order dependence and optimality (R9)" and the statements
that refer to it. All scripts only read. Run them from `ot_depth_runs/`:

| Script | Reads | Gives |
|---|---|---|
| `perm_integrity.py .` | `review/r9/INPUTS.sha256`, `EXPECTED.sha256`, the R9 code, `runs/r9/perm/` | inputs and code unchanged; the rebuilt production blocks reproduce the stored screens; state hash of the Llama-3.2-1B block equal to R8's |
| `perm_crosscheck.py . <dir>` | `runs/r9/perm/`, `runs/r8/fwe_sel_ours/naive/`, and `<dir>/runs/r5_locked_gpt2/` (unpack `review/r345/r345_results.tgz` into `<dir>`) | the exact barycenter and the average of R9 give the per-batch losses of R5 and R8 |
| `perm_geometry.py .` | `runs/r9/perm/*/summary.json` | layers, value of the barycenter objective, atoms, plans, differences of the update, per cell |
| `perm_losses.py .` | the same | loss change, KL, drift and J of the seven blocks at the four gates; paired differences from the production block |
| `perm_facts.py . <out.json>` | summaries and `diffs.npz` | every number cited in the paper (`outputs/perm_facts.json`) and a printed summary |
| `make_order_table.py <perm_facts.json>` | `perm_facts.json` | the rows of the paper's table |
| `verify_paper_r9.py <main.tex> <perm_facts.json> [<r5_paired_contrasts.txt> [<order_table_rows.tex>]]` | the paper source (not in this repository) | each R9 statement of the paper against the recomputed value |

`outputs/` holds the output of each script as run on 2026-12-15 on this
directory tree. Intervals are percentile bootstrap intervals over the 25
batches with 10,000 resamples and fixed seeds: the paired differences from
the production block are those written by `r9_perm.py` (seed 1000 + position);
the intervals of single loss changes are computed in `perm_facts.py` (seed 0).

Names of the blocks in the files: `prod` (the barycenter as run), `perm1`,
`perm2` (units of block i+1 renumbered), `init_x1` (started from the units of
block i), `init_hard` (started from the exact barycenter), `hard` (exact
barycenter, `hard_ot`), `naive` (index-wise average). See `../README.md`.
