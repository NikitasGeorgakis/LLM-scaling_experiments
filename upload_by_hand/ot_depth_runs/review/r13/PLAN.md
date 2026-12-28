# R13 — `naive` and `copy_next` on the four Pythia models of Table 1

Written before the runs. The sha256 of this file is in `INPUTS.sha256`, which
every job verifies when it starts, and in each run's `run_meta.json`.

## 1. Question

On the four Pythia models of Table 1 only the two computations of the
barycenter were screened (`hard_ot` and `barycenter`, R10). On GPT-2 Large and
Llama-3.2-1B the simple constructions were screened too, and `copy_next` gave
the largest loss reduction on every screen where it was measured (R11). R13
screens `naive` and `copy_next` on the Pythia models, so that the comparison
of constructions covers the three model families. No decision rule is fixed
in advance: the author compares from the joined table.

## 2. Jobs

Eight jobs (`r13_jobs.txt`, written by `coverage_r13.py --write-jobs`):
Pythia-410m, 1b, 1.4b and 2.8b (final checkpoints, the revisions of R10),
pool A (25 batches of 8×1024 tokens, the batches of Table 1), `naive` and
`copy_next`, in the two stages of R11 and R12. Stage 1: γ = 0.01, 0.03, 0.1 at
every position. Stage 2, in the same job: γ = 0.2, 0.5, 1 at the three
positions of stage 1 with the lowest minimum, over the stage-1 gates, of the
mean loss change (R2's rule; none if every minimum is ≥ 0). No stored screen
holds a cell of these constructions on these models.

## 3. Arms, protocol and budget

`naive` (index-wise average of the two neighbouring blocks) and `copy_next` (a
copy of the next block), built by `otdepth.build_candidate` through
`R10Builder`; for GPT-NeoX blocks `run_screen_r10.py` gives exactly the
records of `run_screen.py` (`review/r12/tests`). Runner, protocol and batch
scripts as in R12. From the times of R10 on the same H100s: about 5 GPU
hours.

## 4. Comparison

The table of R11 with these cells and those of R10: per model and
construction, the best cell within the KL and drift tolerances (ΔL/L0 and
the break-even shortfall), the smallest J and γ = 1, and every construction
judged by the same two stages. The best cells then enter the out-of-sample
evaluation of R14.

**Prediction, made now.** No cell is retained by any construction.

## 5. Checks (each must pass before the results are used)

- **V1.** γ = 0 is bit-exact, and two builds of the same block are identical,
  in each stage. The runner stops otherwise.
- **V2.** The base loss on pool A equals that of the stored screens of Table 1
  to 1e-5 nats, in each stage. The runner stops otherwise.
- **V3.** `INPUTS.sha256` and `INPUTS_otbli.sha256` hold at the start of every
  job.
- **V4.** The per-batch base losses of every job equal those of R10 to 1e-6
  nats.
- **V5.** The positions of each second stage are recomputed from the stage-1
  records by the analysis and equal those the job ran.
