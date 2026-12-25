# R2: top-3 positions on the full grid, refinement, and the latency term of C_eff

Prepared 2026-11-16; run in November 2026 (results at the end). Nothing here
changes the selection rule.

## Why

The original screens (E2-E5, E7 and the trajectory test) used the **small**
gate grid (gamma <= 0.1) and saved per-batch differences only for the screen,
not for the refinement. R2 re-evaluates, for every screen run, the three
positions where the original run came closest to a loss reduction, on the
**full** grid (gamma up to 1), with refinement at the best of the three, and
now keeps the refinement's per-batch differences. Separately, it measures the
latency of one inserted block, the latency term of C_eff, for four
representative candidates (see "Latency" below).

## What runs

| Script | Runs | Est. GPU time | `--time` |
|---|---|---|---|
| `r2_gpt2.sbatch` | E3 (copy_next, hard_ot), E5 (pools A, D, E), E7 (OpenWebText, WikiText): 7 screens; latency for gpt2-large copy_next@34 and barycenter@11 | ~88 min | 4 h |
| `r2_pythia.sbatch` | E2 (410m, 1b, 1.4b, 2.8b), E4 (1.4b at step1000-step64000): 11 screens; latency for pythia-410m barycenter@5 and pythia-1.4b barycenter@2 | ~155 min | 7 h |
| `r2_prereg.sbatch` | trajectory test, pythia-410m at step512-step143000: 9 screens | ~49 min | 3 h |

Every screen command is

    run_screen.py --model-key <same> [--revision <same>] --construction <same>
        --pool <same> --grid full --refine --refine-at <top1>
        --positions <top1>,<top2>,<top3> --device cuda --out runs/r2_<original run>

with no `--confirm-pool`. Model, revision, construction, pool and n_batches are
taken from the original run's `screen.npz` metadata (checked command by
command against `positions.json`). Pools are given relative to
`ot_depth_runs/` (some original runs recorded an absolute path).

Outputs per run: `screen.csv`, `screen.npz`, `summary.json` (with
`refine_records`) and the new `refine_diffs.npy` ([len(refine grid),
n_batches]; row k is the k-th key of `refine_records`, i.e. the sorted
refine grid). Latency: `runs/r2_latency/<model>_<construction>_p<i>.json`.

## Position selection (`positions.json`, `make_positions.py`)

For each run: for every screened position, the minimum over the run's own
grid (gamma > 0) of the mean paired dL over the 25 selection batches; keep the
3 lowest. Reproduce with `python3 review/r2/make_positions.py` from
`ot_depth_runs/` (CPU, reads `runs/*/screen.npz`).

Skipped, with reason (also recorded in `positions.json`):

- `e4_step143000`: identical to `e2_pythia-1.4b` (diffs equal elementwise,
  same L0 and pool hash).
- `e4_step512`: every mean dL over (position, gamma > 0) is >= 0 (minimum
  +1.43e-7).
- `e5_maxt`: not a screen run (no `screen.npz`).
- `calibration_*`, `prereg410m_secondary_confirm`: not part of R2.
- `e3_copy_next` position 34: covered by R1 (`runs/r1_copy_next_p34_*`), so
  the next three positions are used.

Notes:

- `prereg410m_step143000` is likewise identical to `e2_pythia-410m` (same
  diffs). It is kept in `r2_prereg.sbatch` so that the trajectory set stays
  complete; it repeats `r2_e2_pythia-410m` (~5 min).
- `prereg410m_step512`: the third position (7) has min mean dL +1.9e-8
  (not negative); only two positions there show any reduction.
- `e3_copy_next` and `e3_hard_ot` originally ran on the 200-record pool_A
  (sha256 `3f0e3eb9...`); `pools/pool_A.jsonl` is now the padded version
  (`f252518f...`). With the gpt2-large tokenizer `pack_pool` takes exactly the
  same tokens from both (records [0,200), `review/r6_r7/packcheck_out.txt`),
  so the evaluated data are identical; only `pool_sha256` in the new
  `summary.json` differs.

## Latency (`measure_latency.py`)

Builds the candidate as `run_screen.py` does and times one forward pass over 5
selection batches: 5 untimed warm-up rounds, then 10 timed rounds, each with
the model **without** the inserted block and with the block at gamma=0 (A) and
gamma=1 (B); medians. The JSON fields that enter `C_eff`:

- `param_frac`: parameters of the block over those of the expanded model; it
  stands for FLOPs, memory and parameters (omega = 1/4 each);
- `lat_frac_vs_base`: the latency that the block adds to the model without it;
- `C_eff_vs_base` = 0.75*param_frac + 0.25*lat_frac_vs_base.

| Model | Block timed | Latency of one block | C_eff |
|---|---|---|---|
| GPT-2 Large | copy_next at 34; barycenter at 11 | 2.68 %; 2.68 % | 0.0253 |
| Pythia-410m | barycenter at 5 | 3.77 % | 0.0320 |
| Pythia-1.4b | barycenter at 2 | 3.91 % | 0.0356 |

`GatedBlock.forward` runs the block at every gamma, so A and B have the same
compute; `lat_frac` (B against A), `C_eff_as_coded` and `C_eff_corrected`
therefore leave out the latency of the block. `../latency_extra/` times the
other three models, and `../../results/ceff.csv` holds the values of all six.

## Before submitting (on Kuma)

1. Copy the files listed in `~/Documents/ScalingPaper/r2_prep_report.md` to
   `~/ot_depth_runs/` (`.sbatch` files with LF line endings).
2. `source $HOME/venvs/otbli/bin/activate; export HF_HOME=/scratch/georgaki/hf_cache`
3. `python3 prefetch_r2.py` (login node), then `python3 prefetch_r2.py --verify`.
4. `mkdir -p logs; sbatch r2_gpt2.sbatch; sbatch r2_pythia.sbatch; sbatch r2_prereg.sbatch`

`run_screen.py` imports the gate constants from `~/otbli` (`otbli.config.GateConfig`),
as before; that checkout must be present.

## Time estimate

Per run: 60 s load + 4 x (original seconds per position) x 10/7. That is three
screened positions on the full grid (10 non-zero gammas instead of 7) plus one
refinement (about one more full-grid position). The same formula gives 348 s
for R1 against the 296 s it took. The latency measurements are budgeted at
~5 min each. `--time` is about 2.5x the estimate.

## Results (added 2026-12-10)

`r2_results.tgz` (sha256 `f876e719b8927906599a86e750a6de4ec1cefdb9d7eb8a31bfb7e967e0e1348d`) holds the outputs of jobs 4977595
(GPT-2 Large), 4977596 (Pythia) and 4977597 (trajectory checkpoints):
`runs/r2_*/` (`summary.json`, `screen.csv`, `screen.npz`,
`refine_diffs.npy`), `runs/r2_latency/*.json`, the job logs and
`env_home_versions.txt`. Unpack with `tar xzf r2_results.tgz -C <dir>`.

`analyze_r2.py <dir> <out.json> [<summary.csv>]` recomputes, for every run and
screened position, the terms of J (C_eff from `../../results/ceff.csv`), the
minimum of J over gamma > 0, the loss-only optima with bootstrap intervals and
the shortfall factor, and prints a summary table; with a third argument it
writes `r2_summary.csv`, one row per run and position (81 rows).
`../stats/README.md` shows how to rerun it from this repository.
