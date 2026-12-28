# R9: analysis

Scripts and captured outputs behind the paper's Appendices D.6 (item 1: the
order dependence of the barycenter), D.7 (item 3: KL and D_rep on every batch)
and G.2 (item 4: the tokens that the screens evaluate), and the statements that
refer to them; and those of item 2, on the OT-DUS arms of Appendix E. All
scripts only read (`make_r9_34_sections.py` writes the LaTeX
it is given a path for); `C_eff` is that of `results/ceff.csv`. Run them from
`ot_depth_runs/`:

| Script | Reads | Gives |
|---|---|---|
| `perm_integrity.py .` | `review/r9/INPUTS.sha256`, `EXPECTED.sha256`, the files at tag `v2.2` (through git), `runs/r9/perm/` | the inputs, the plan and the code of the run are those of tag `v2.2`; the rebuilt production blocks reproduce the stored screens; state hash of the Llama-3.2-1B block equal to R8's |
| `perm_crosscheck.py . <dir>` | `runs/r9/perm/`, `runs/r8/fwe_sel_ours/naive/`, and `<dir>/runs/r5_locked_gpt2/` (unpack `review/r345/r345_results.tgz` into `<dir>`) | the exact barycenter and the average of R9 give the per-batch losses of R5 and R8 |
| `perm_geometry.py .` | `runs/r9/perm/*/summary.json` | layers, value of the barycenter objective, atoms, plans, differences of the update, per cell |
| `perm_losses.py .` | the same | loss change, KL, drift and J of the seven blocks at the four gates; paired differences from the production block |
| `perm_facts.py . <out.json>` | summaries and `diffs.npz` | every number cited in the paper (`outputs/perm_facts.json`) and a printed summary |
| `make_order_table.py <perm_facts.json>` | `perm_facts.json` | the rows of the paper's table |
| `verify_paper_r9.py <main.tex> <perm_facts.json> [<r5_paired_contrasts.txt> [<order_table_rows.tex>]]` | the paper source (not in this repository) | each item-1 statement of the paper against the recomputed value |
| `r8pos6_facts.py .` | `runs/r9/r8pos6/`, `runs/r8/fwe_sel_otdus/`, `runs/r8/pile_H/` | item 2: integrity checks; the plans of the log-domain solver; both arms at position 6 with them, against R8; half of the next block against `otdus_released` |
| `r1b_kl_facts.py runs/r9/r1b_kl <out.json>` | `runs/r9/r1b_kl/` | item 3: integrity checks; per gate KL and drift, first batch against all batches; J, feasibility and break-even multipliers with each |
| `pool_tokens_facts.py runs/r9/pool_tokens/pool_tokens.json review/r9/pool_doc_subsets.json <out.json>` | the same | item 4: labels reproduced; tokens per pool and tokenizer by subset; concentration on documents; pool A against the paper's table |
| `make_r9_34_sections.py <r1b_kl_facts.json> <pool_tokens_facts.json> <pool_tokens.json> <pool_doc_subsets.json> <dir>/review/r4b/components_pool_A.json <out.tex> [<numbers.json>]` | the outputs above, and `review/r4b_r1b/r4b_r1b_results.tgz` unpacked into `<dir>` | the paper's appendix subsections on items 3 and 4, every number from the files |
| `verify_paper_r9_34.py <main.tex> <r1b_kl_facts.json> <pool_tokens_facts.json> <r9_34_numbers.json> <r9_34_sections.tex>` | the paper source and the outputs above | each statement of the paper on items 3 and 4 |

`outputs/` holds the output of each script on this directory tree. The
`verify_*` outputs are those for the paper of 25 December 2026; the appendix
numbers in the names of their checks are older. Intervals
are percentile bootstrap intervals over the 25 batches with 10,000 resamples
and fixed seeds: the paired differences from the production block are those
written by `r9_perm.py` (seed 1000 + position); the intervals of single loss
changes are computed in `perm_facts.py` (seed 0).

Names of the blocks in the files: `prod` (the barycenter as run), `perm1`,
`perm2` (units of block i+1 renumbered), `init_x1` (started from the units of
block i), `init_hard` (started from the exact barycenter), `hard` (exact
barycenter, `hard_ot`), `naive` (index-wise average). See `../README.md`.
