# R14 — Out-of-sample check of the best cell of every construction

Written before the runs of R12 and R13 had finished, and so before any of the
cells below was known. The sha256 of this file is in `INPUTS.sha256`, which
every job verifies when it starts, and in each run's `run_meta.json`.

## 1. Question

The comparison of constructions (R10–R13) reports, for each screen and
construction, the best cell: the largest loss reduction within the KL and
drift tolerances over all the cells of that construction. A maximum over
hundreds of noisy cells overstates the effect, and more so for a construction
with more cells. R14 evaluates every best cell once, unchanged, on batches
that were not used to choose it, so that the constructions can be compared
without this bias. No decision rule is fixed in advance: the author compares
from the joined table (Section 4).

## 2. Cells

| Screen (selection pool) | Constructions | Confirmation pool |
|---|---|---|
| GPT-2 Large on A, D and E (Pile train) | `hard_ot`, `barycenter`, `naive`, `copy_next` | `C_final`: 3,000 Pile train documents in none of A, D, E |
| GPT-2 Large on H (Pile validation) | the same | `H_conf` (Pile test) |
| Pythia-410m, 1b, 1.4b, 2.8b on A | the same | `C_final` |
| Llama-3.2-1B on FineWeb-Edu (`L_sel`) | the same and OT-DUS, released and aligned | `L_conf` |
| Llama-3.2-1B on H | the same six | `H_conf` |

The cell of a construction on a screen is its best cell in the joined table
of `review/r14/table_r14.py` (the rule of `review/r11/table_r11.py`, T1:
the largest loss reduction within the tolerances over the grid points the
construction has; ties go to the smaller γ, then the smaller position). A
construction without a loss reduction within the tolerances has no cell: its
gate stays at 0. The cells, with the state hash that the screen recorded for
the block where there is one, are written to `r14_cells.json` after R12 and
R13 have finished and before any R14 job runs. This plan, the rule and the
analysis do not change afterwards.

## 3. Protocol

`oos_r14.py`, one job per model and confirmation pool (eight jobs). A base
pass on 40 batches of 8×1024 tokens; for each cell, the block rebuilt by the
construction code of its screen (`R10Builder`; `R8Builder` for OT-DUS), its
state hash compared with the one recorded by the screen, and at the cell's γ
the paired per-batch loss change, its mean, a 95% bootstrap interval (10,000
resamples), a one-sided t-test, KL and drift. For every two constructions of
the same screen, the paired difference on the same batches, its interval and
the verdict of R8 (the first is better iff the interval is below 0 and
|mean| ≥ δ = 1e-3 nats). About one GPU hour.

## 4. Report

For each screen and construction: the in-sample best (ΔL/L0) next to the
confirmation value and its interval; the shrinkage from one to the other;
the pairwise verdicts; and, over the screens, how often each construction
has the largest confirmed reduction.

**Prediction, made now.** The confirmed reductions are smaller than the
in-sample ones, and none reaches the break-even of its cell.

## 5. Checks (each must pass before the results are used)

- **V1.** Every rebuilt block has the state hash recorded by its screen,
  where one is recorded. A cell whose block differs is reported and left out.
- **V2.** The base loss on the confirmation pool equals the stored one where
  there is one: GPT-2 Large on `C_final` (R1b, R9: 2.749914714694023) and
  Llama-3.2-1B on `L_conf` (R8: 2.383135363459587), to 1e-5 nats. The job
  stops otherwise.
- **V3.** `INPUTS.sha256` (plan, cells, code, pools) and `INPUTS_otbli.sha256`
  hold at the start of every job.
- **V4.** No cell is evaluated on its selection pool. The job stops
  otherwise.
