# R10 — Exact barycenter and the Sinkhorn approximation, on the same screens

Written before the runs. The sha256 of this file is in `INPUTS.sha256`, which
every job verifies when it starts, and in each run's `run_meta.json`.

## 1. Question

Eq. (2) of the paper defines the inserted MLP as the free-support W2
barycenter of the units of the two neighbouring blocks. It has been computed
in two ways:

- `hard_ot`: the exact solution for layers of equal width, a minimum-cost
  one-to-one matching of the units and the matched midpoints;
- `barycenter`: the entropic free-support iteration (Sinkhorn), started from
  the index-wise average. Almost every earlier screen used it.

R10 completes the screens so that both computations are measured on the same
cells of the same six models, with the same batches. A cell that a stored
screen already holds is not run again. No decision rule is fixed in advance:
the author compares the two from the joined table (Section 5).

## 2. Cells

A cell is (model, construction, position, γ) with γ in the full grid (1e-4 to
1), on the selection pool of the model: 25 batches of 8×1024 tokens, packed by
`otdepth.pack_pool`.

| Model | Revision | Positions | Selection pool |
|---|---|---|---|
| GPT-2 Large | `32b71b1` | 35 | pool A |
| Pythia-410m | `9879c9b` | 23 | pool A |
| Pythia-1b | `f73d7dc` | 15 | pool A |
| Pythia-1.4b | `fedc38a` | 23 | pool A |
| Pythia-2.8b | `2a259cd` | 31 | pool A |
| Llama-3.2-1B | `4e20de3` | 15 | FineWeb-Edu `L_sel` |

Stored screens of the same models, pools and batches (`review/r10/coverage.py`,
`SOURCES`):

| Model | `hard_ot` | `barycenter` |
|---|---|---|
| GPT-2 Large | γ ≤ 0.1 at every position (E3); full grid at 14, 16, 34 (R2) and 11 (R5) | γ ≤ 0.1 at every position (E5); full grid at 11, 16, 17 (R2) and 11 (R5) |
| Pythia-410m | none | full grid at every position (R3, `step143000`, the weights of `main`) |
| Pythia-1b | none | γ ≤ 0.1 at every position (E2); full grid at 2, 5, 6 (R2) |
| Pythia-1.4b | none | γ ≤ 0.1 at every position (E2); full grid at 2, 4, 9 (R2) |
| Pythia-2.8b | none | γ ≤ 0.1 at every position (E2); full grid at 1, 2, 3 (R2) |
| Llama-3.2-1B | none | full grid at every position (R8) |

Where two stored screens hold the same cell, their mean loss changes agree to
7e-7 nats. R10 runs the other cells: 1,439, in ten jobs (`r10_jobs.txt`,
written by `coverage.py --write-jobs`, which also checks that stored cells and
jobs give every cell once). The exploratory cells of R9 (four values of γ at
one or two positions of Pythia-410m, Pythia-1.4b and Llama-3.2-1B) are not
used; they are measured again as part of their positions.

## 3. Arms

- `hard_ot` and `barycenter`, τ = ½ (`r10_constructions.py`).
- `barycenter`: η = 0.05, 25 rounds, 80 Sinkhorn iterations, cost divided by
  its mean, as in every earlier screen.
- Coordinates of the units: `otdepth.mlp_descriptors` for GELU blocks; the
  gauge-fixed coordinates of R8 for SwiGLU blocks.
- For GELU models both arms are built by `otdepth.build_candidate`, the code
  of the earlier screens. For Llama-3.2-1B `barycenter` is R8's arm and
  `hard_ot` is the exact variant of R9.

## 4. Protocol

`run_screen_r10.py` (the R8 runner with these arms, every architecture and a
list of γ values; `make_run_screen_r10.py` lists the differences), one job per
model and construction: one base pass, then the positions and γ values of the
job. No refinement and no locking, as in most stored screens. Every cell
stores the mean and per-batch loss change, KL and drift.

## 5. Comparison

The stored and new cells are joined into one table per model, both
constructions side by side, with J computed from the C_eff of the paper
(`review/latency_extra/ceff_corrected.json`). E2, E3 and E5 stored the loss
change of every cell but KL and drift only at the selected γ; in their cells J
is a lower bound (KL = drift = 0). For each model and construction:

- **T1.** Retained cells under J: the selection rule of the paper (minimum of
  J over the feasible gates, smallest γ on ties, loss reduction above
  δ = 1e-3 nats).
- **T2.** Every cell and gate: paired difference between the constructions per
  batch, with a 95% bootstrap interval (10,000 resamples); per gate, the number
  of positions where `hard_ot` is better, worse or not different.
- **T3.** The best cell: the largest loss reduction within the KL and drift
  tolerances, ΔL/L0, J and the break-even shortfall.
- **T4.** Full strength: ΔL/L0 at γ = 1 at every position.

**Out of sample, after the table.** The best cell of each construction in
each model is evaluated once on the confirmation pool (pool C; `L_conf` for
Llama-3.2-1B), 40 batches, unless that measurement exists (R8).

**Prediction, made now.** No cell is retained by either construction.

## 6. Checks (each must pass before the results are used)

- **V1.** γ = 0 is bit-exact for every arm, and two builds of the same block
  are identical. The runner stops otherwise.
- **V2.** The base loss on the selection pool equals that of the stored
  screens to 1e-5 nats. The runner stops otherwise.
- **V3.** `INPUTS.sha256` and `INPUTS_otbli.sha256` hold at the start of
  every job: plan, code, pools and GateConfig are unchanged.
- **V4.** The per-batch base losses of every job equal those of the stored
  screens of the same model to 1e-6 nats, so that stored and new cells are
  paired batch by batch.
- **V5.** On small random models of the three architectures, tested before
  the runs: `run_screen_r10.py` gives the records of `run_screen.py` (GELU,
  both arms) and of `run_screen_r8.py` (SwiGLU), and a list of γ values gives
  the same records as the full grid at those γ.

## 7. Scope

R10 covers the final checkpoints on pool A and Llama-3.2-1B on FineWeb-Edu.
The other screens (training checkpoints, other text, the two pre-specified
analyses) stay as they ran, with the Sinkhorn computation.

## 8. Budget

About 9.6 GPU-hours on H100; ten jobs in parallel, the longest (Pythia-2.8b,
`hard_ot`) about 3.5 hours.

## 9. Amendments (append only; reason, effect)

None.
