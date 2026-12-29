# R11 — `hard_ot` on the screens where other constructions were also screened

Written before the runs. The sha256 of this file is in `INPUTS.sha256`, which
every job verifies when it starts, and in each run's `run_meta.json`.

## 1. Question

R10 measured both computations of eq. (2), `hard_ot` (exact matching) and
`barycenter` (entropic iteration), on the same cells of the six final models
on their selection pools. Outside those six screens, `hard_ot` was never
run. R11 runs it on the four stored screens of the barycenter where other
constructions were also screened, so that the two computations can be
compared there, and then the better one with the other constructions. No
decision rule is fixed in advance: the author compares from the joined table
(Section 5).

## 2. Screens

| Screen | Other constructions stored | `barycenter` stored |
|---|---|---|
| Llama-3.2-1B, pool H | `naive`, `copy_next`, OT-DUS aligned and released: full grid at every position (R8) | full grid at every position (R8) |
| GPT-2 Large, pool H | `copy_next`: full grid at 11 and 34 (R4b) | full grid at every position (R4b) |
| GPT-2 Large, pool D | `copy_next`: full grid at 34 (R1) | γ ≤ 0.1 at every position (E5); full grid at 16, 17, 18 (R2) |
| GPT-2 Large, pool E | `copy_next`: full grid at 34 (R1) | γ ≤ 0.1 at every position (E5); full grid at 11, 17, 18 (R2) |

Models, revisions and pools are those of the stored screens: 25 batches of
8×1024 tokens, packed by `otdepth.pack_pool`. The other 32 stored screens of
the barycenter outside Table 1 (`coverage_r11.py`, `screens()`) are not run.

## 3. Jobs

Six jobs (`r11_jobs.txt`, written by `coverage_r11.py --write-jobs`, which
checks that no job runs a cell that a stored screen holds):

- **Llama-3.2-1B on H, `hard_ot`:** the full grid at every position, the cells
  of the other five constructions.
- **GPT-2 Large on D, E and H, `hard_ot`, in two stages in one job.** Stage 1:
  γ = 0.01, 0.03, 0.1 at every position. Stage 2: γ = 0.2, 0.5, 1 at the three
  positions with the lowest minimum, over the stage-1 gates, of the mean loss
  change on the selection batches (the rule by which R2 chose the positions
  of the stored screens; no position if every minimum is ≥ 0), and at the
  positions where `copy_next` has the full grid (34; 11 and 34 on H).
- **GPT-2 Large on D and E, `barycenter`:** γ = 0.2, 0.5, 1 at position 34,
  which E5 and R2 lack, so that the three constructions share the full grid
  there.

Why two stages for GPT-2 Large. In the 38 full-grid screens of a construction
that exist (R10 for both constructions; R3, R4, R4b and R8 for the
barycenter), the cell with the largest loss reduction within the tolerances
is at γ ≥ 0.01 in all 38, and the two stages find that same cell in 37. In
the 38th (barycenter, GPT-2 Large on H) they find −0.132 % of L0 at (16, 0.2)
instead of −0.133 % at (34, 0.5). For Llama-3.2-1B, where building the block
dominates, the full grid costs about 0.2 GPU hours more and gives exactly the
cells of the other five constructions.

## 4. Arms, protocol and budget

Those of R10, unchanged: `r10_constructions.py` (τ = ½; `barycenter` with
η = 0.05, 25 rounds, 80 Sinkhorn iterations, cost divided by its mean;
`hard_ot` gauge-fixed for SwiGLU blocks) and `run_screen_r10.py`, one base
pass per stage, no refinement, no locking. Every cell stores the mean and
per-batch loss change, KL and drift. From the time per position of the R10
jobs on the same H100s: about 4 GPU hours in all.

## 5. Comparison

Per screen, the stored and new cells joined, J computed from the C_eff of the
paper (`review/latency_extra/ceff_corrected.json`; J is a lower bound in the
cells of E-runs, as in R10). For each construction: retained cells under J,
the best cell within the KL and drift tolerances (ΔL/L0 and the break-even
shortfall), and ΔL/L0 at γ = 1. Where the constructions have different cells,
the comparison is also given on the cells they share, and with the two-stage
selection of Section 3 applied to every construction that has the full grid.

**Prediction, made now.** No cell is retained by any construction.

## 6. Checks (each must pass before the results are used)

- **V1.** γ = 0 is bit-exact, and two builds of the same block are identical,
  in each stage. The runner stops otherwise.
- **V2.** The base loss on the selection pool equals that of the stored
  screen to 1e-5 nats (stored values agree to 7e-8), in each stage. The
  runner stops otherwise.
- **V3.** `INPUTS.sha256` and `INPUTS_otbli.sha256` hold at the start of every
  job: plan, code, the pools and GateConfig are unchanged.
- **V4.** The per-batch base losses of every job equal those of the stored
  screen to 1e-6 nats, so that stored and new cells are paired batch by
  batch.
- **V5.** The positions of stage 2 are recomputed from the stage-1 records
  by the analysis and equal those the job ran; the log prints them.
