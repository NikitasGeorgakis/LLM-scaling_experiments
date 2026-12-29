# R3 / R4 / R5: what runs and why

Prepared 2026-11-17, before the runs; run in November 2026 (results at the end).
All screens use the unchanged selection rule (`otdepth.select_gamma`, constants
from `otbli.config.GateConfig`).

## R3: the trajectory test as written

`preregistration_trajectory.md` selects the top position at **gamma = 1**. The
original runs (`runs/prereg410m_step*`) used the small grid (gamma <= 0.1), so
`prereg_trajectory_test.py` fell back to gamma = 0.1, the deviation reported in
the paper. R3 repeats the nine Pythia-410m screens on the **full** grid, which
contains gamma = 1, and then runs the existing analysis unchanged on them.

- `r3_prereg.sbatch`: pythia-410m at step512, 1000, 2000, 4000, 8000, 16000,
  32000, 64000, 143000; barycenter, `--grid full --positions all --refine`,
  no `--confirm-pool`, pool `pools/pool_A.jsonl`; outputs
  `runs/r3_prereg410m_step<N>/`. The folder name must contain `step<N>`
  because the analysis script takes the step from that pattern.
- Analysis, afterwards on CPU (the script and its `--runs-glob` option already exist):

      python3 prereg_trajectory_test.py --runs-glob 'runs/r3_prereg410m_step*/screen.npz'

  Its `argmin |gamma - 1|` now selects gamma = 1 itself. The small-gamma slope
  uses gamma <= 0.01, which both grids share.

## R4: held-out Pile

Every pool so far comes from the Pile **train** split. Pythia was trained on
the Pile, so R4 repeats the screens on documents from the Pile's own
**validation** split (selection) and keeps the **test** split for a
confirmation if any candidate is retained.

- Pools (login node, once): `bash make_heldout_pools.sh` builds
  `pools_heldout/H_sel.jsonl` (1500 docs, validation, `val.jsonl.zst`) and
  `pools_heldout/H_conf.jsonl` (1500 docs, test, `test.jsonl.zst`), with their
  own `pools_heldout/manifest.json` (`pools/manifest.json` is untouched), and
  writes the subset mix of each pool to `pools_heldout/components.json`
  (`pool_components.py`).
  - `make_pools.py` gained an optional `--data-files`. With datasets 5.0.1,
    `get_dataset_split_names("monology/pile-uncopyrighted")` returns only
    `['train']`: the repo has no split config, and the `train/` directory
    hides `val.jsonl.zst` / `test.jsonl.zst` from automatic split inference.
    Without `--data-files` the behaviour is unchanged.
  - `pool_components.py` re-streams each source exactly as `make_pools.py`
    consumed it and checks the rebuilt pool against the manifest sha256 before
    reporting the mix (pool files store only the text).
- `r4_prereg.sbatch`: as R3, with `--pool pools_heldout/H_sel.jsonl`, outputs
  `runs/r4_prereg410m_step<N>/`.
- `r4_e2_small.sbatch`: E2 for pythia-410m, 1b, 1.4b (final checkpoint) on
  H_sel, outputs `runs/r4_e2_<model>/`.
- `r4_e2_28b.sbatch`: the same for pythia-2.8b (separate job, it is the longest).
- The three R4 jobs stop at once, with a message, if `pools_heldout/H_sel.jsonl`
  is missing.
- No confirmation is run here. H_conf is used only if a screen retains a
  candidate.

## R5: E1 with saved output

E1 in the paper has two steps, and its verdict so far exists only in a job
log. `r5_e1.sbatch` runs both and keeps their output:

1. `build_locked_gpt2.py --pool pools/pool_A.jsonl --device cuda --out runs/r5_locked_gpt2`
   (RUNBOOK section 7). This applies J (`od.select_gamma`, unchanged) to the
   4 constructions (copy_next, hard_ot, barycenter, naive) at (F12,F13) on the
   full grid, and locks a construction only if gamma* > 0. The script now
   also saves, for every construction:
   - `records_<construction>.json`: per gamma, `dL_raw`, `KL`, `rep`, `Ceff`,
     `feasible` and `J`. J is computed with the same formula and constants
     as `select_gamma`, whose J is a nested function there.
     `J_reproduces_select_gamma` re-applies select_gamma's rules to these J
     values and must equal the gamma* that select_gamma returned.
   - `diffs_<construction>.npy`: per-batch dL, [len(grid), 25].
   Selection and locking are unchanged.
2. `run_final_pool.py` (RUNBOOK section 8, `--out runs/r5_e1_final`) with
   candidates `"runs/r5_locked_gpt2/*.pt"` plus the two E3 globs of the RUNBOOK
   (`runs/e3_copy_next/locked/*.pt`, `runs/e3_hard_ot/locked/*.pt`), evaluated
   once on the untouched pool `C_final`. The `*.pt` glob does not match the
   new `records_*.json` / `diffs_*.npy`.

The globs are expected to be **empty**: E1 locked 0/4 and E3's refinement fell
back to gamma = 0. Previously, `run_final_pool.py` with no matching file wrote
`final.json` (empty results) and then crashed on `final.csv` (`results[0]`).
It now prints how many candidate files matched, records `candidate_globs` and
`candidate_files` in `final.json`, and writes a header-only `final.csv`. The
saved output then documents the E1 verdict: step 1's per-gamma records show
why each construction was not locked, and step 2 gives the base loss on
C_final. With candidates present, the behaviour is unchanged.

## Order on Kuma

1. Copy `ot_depth_runs/` to `~/ot_depth_runs` (`.sbatch` files with LF line
   endings).
2. Login node: `source $HOME/venvs/otbli/bin/activate; export HF_HOME=/scratch/georgaki/hf_cache`
3. `bash make_heldout_pools.sh` (network; needed by R4 only).
4. `python3 prefetch_r2.py --verify` (now also reads the R3-R5 sbatch
   files; no model/revision beyond those prefetched for R2 is needed).
5. `sbatch r3_prereg.sbatch; sbatch r4_prereg.sbatch; sbatch r4_e2_small.sbatch; sbatch r4_e2_28b.sbatch; sbatch r5_e1.sbatch`

All jobs continue past a failed run and end with
`=== <JOB> DONE: N succeeded, M failed (of K) ===`.

## Time estimate

Seconds per screened position, from the R2 logs: 410m ~70, 1b ~124, 1.4b ~190,
2.8b ~343. Positions: 23, 15, 23, 31. Refinement runs only if a position
retains a gate, so it is not budgeted. `--time` is ~2x, rounded up.

| Job | Runs | Estimate | `--time` |
|---|---|---|---|
| r3_prereg | 9 x 410m | ~250 min | 9 h |
| r4_prereg | 9 x 410m | ~250 min | 9 h |
| r4_e2_small | 410m, 1b, 1.4b | ~134 min | 5 h |
| r4_e2_28b | 2.8b | ~178 min | 6 h |
| r5_e1 | gpt2-large: 4 constructions x full grid at (F12,F13), then base pass on 40 batches | ~27 min | 1 h |

## Results

`r345_results.tgz` holds the outputs: the run folders (`runs/`), the logs of the
five jobs (`logs/`), and the manifest and subset mix of the held-out pools
(`pools_heldout/`). Every run finished.

| Job | Id | Runs | Outcome |
|---|---|---|---|
| r3_prereg | 4979306 | 9 | gamma* = 0 at every position |
| r4_prereg | 4979307 | 9 | gamma* = 0 at every position |
| r4_e2_small | 4979308 | 3 | gamma* = 0 at every position |
| r4_e2_28b | 4979309 | 1 | gamma* = 0 at every position |
| r5_e1 | 4979310 | 2 | gamma* = 0 for all four constructions; no candidate to confirm |

Tables: `../../results/R3/`, `../../results/R4/` and `../../results/R5/`.
