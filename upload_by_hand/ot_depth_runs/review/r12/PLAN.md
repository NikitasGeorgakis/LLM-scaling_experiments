# R12 — `naive` and `copy_next` on the GPT-2 Large screens of the comparison

Written before the runs. The sha256 of this file is in `INPUTS.sha256`, which
every job verifies when it starts, and in each run's `run_meta.json`.

## 1. Question

The table of R11 (`review/r11/results/r11_table.txt`, T1) puts side by side
every construction screened on six screens. On the four GPT-2 Large screens
two constructions have gaps: `naive` was screened only at position 11 of
pool A (R5), and `copy_next` only at position 34 of pools D and E (R1) and at
11 and 34 of pool H (R4b). R12 fills them with the two stages of R11, so that
on every GPT-2 Large screen `hard_ot`, `barycenter`, `naive` and `copy_next`
have the cells of the two stages. No decision rule is fixed in advance: the
author compares from the joined table (Section 4).

OT-DUS is not run. The released code (`third_party/OpT-DeUS`, ported in
`r8_constructions.py`) is written for Llama layers (separate q, k, v
projections, a gate/up/down MLP, no biases); a version for GPT-2 blocks would
be a new method, not the published one.

## 2. Jobs

Seven jobs (`r12_jobs.txt`, written by `coverage_r12.py --write-jobs`, which
checks that no job runs a cell that a stored screen holds). Stage 1:
γ = 0.01, 0.03, 0.1. Stage 2, in the same job: γ = 0.2, 0.5, 1 at the three
positions of stage 1 with the lowest minimum, over the stage-1 gates, of the
mean loss change (R2's rule; none if every minimum is ≥ 0) and at the
positions where `copy_next` has the full grid, as for `hard_ot` in R11. A
position whose full grid is stored is not run again.

| Pool | `naive` | `copy_next` |
|---|---|---|
| A | stage 1 at every position but 11 (full grid in R5); stage 2 at the 3 best and 0, 1, 34 | not run: γ ≤ 0.1 at every position (E3), full grid at 0, 1, 11 (R2) and 34 (R1) |
| H | stage 1 at every position; stage 2 at the 3 best and 11, 34 | stage 1 at every position but 11 and 34 (full grid in R4b); stage 2 at the 3 best |
| D | stage 1 at every position; stage 2 at the 3 best and 34 | stage 1 at every position but 34 (full grid in R1); stage 2 at the 3 best |
| E | as D | as D |

## 3. Arms, protocol and budget

`naive` (index-wise average of the two neighbouring blocks, no matching) and
`copy_next` (a copy of the next block), built by `otdepth.build_candidate`
through `R10Builder`: the code of `run_screen.py`, which produced the stored
screens of both. On small GELU models `run_screen_r10.py` gives exactly the
records and per-batch differences of `run_screen.py` for both arms
(`review/r12/tests`). Runner and protocol as in R11: `run_screen_r10.py`, one
base pass per stage, no refinement, no locking. From the times of R11 on the
same H100s: about 4.5 GPU hours.

## 4. Comparison

The table of R11 (`review/r11/table_r11.py`) with the new cells: per screen
and construction, the best cell within the KL and drift tolerances (ΔL/L0 and
the break-even shortfall), the smallest J, γ = 1, and every construction
judged by the same two stages (T2).

**Prediction, made now.** No cell is retained by any construction.

## 5. Checks (each must pass before the results are used)

- **V1.** γ = 0 is bit-exact, and two builds of the same block are identical,
  in each stage. The runner stops otherwise.
- **V2.** The base loss on the selection pool equals that of the stored
  screens to 1e-5 nats, in each stage. The runner stops otherwise.
- **V3.** `INPUTS.sha256` and `INPUTS_otbli.sha256` hold at the start of every
  job: plan, code, the pools and GateConfig are unchanged.
- **V4.** The per-batch base losses of every job equal those of the stored
  screens to 1e-6 nats.
- **V5.** The positions of each second stage are recomputed from the stage-1
  records by the analysis and equal those the job ran.
