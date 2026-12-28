# R10-R14: every construction on ten screens, and the best cells on fresh text

Run on 22-23 December 2026. The comparison of the constructions needs every
construction at every position of the same screens. It covers ten: the six
models on their selection pools (GPT-2 Large and Pythia 410m-2.8b on pool A,
Llama-3.2-1B on FineWeb-Edu), GPT-2 Large on D, E and H, and Llama-3.2-1B on
H. R10-R13 evaluate the grid points that no earlier screen holds; R14
evaluates the best cell of each construction on each screen once, on a
confirmation pool.

| Run | What it adds | Jobs | Grid points |
|---|---|---|---|
| R10 | `hard_ot` on the six models, and the entropic `barycenter` on GPT-2 Large and Pythia 1b-2.8b, on the selection pools | 10 | 1,439 |
| R11 | `hard_ot` for GPT-2 Large on D, E and H and for Llama-3.2-1B on H; `barycenter` at position 34 of GPT-2 Large on D and E | 6 | 507 |
| R12 | GPT-2 Large: `naive` on A, D, E and H; `copy_next` on D, E and H | 7 | 804 |
| R13 | Pythia 410m-2.8b on A: `naive` and `copy_next` | 8 | 624 |
| R14 | the best cell of every construction on every screen, on pools C, H' and the FineWeb-Edu confirmation pool; paired differences between constructions | 8 | 44 cells, 78 pairs |

**Results.** No gate is kept in any of them, and `J > 0` for all 44 cells of
R14. Tables: `../../results/ten_screens.md`; every grid point:
`../../results/R10/` to `R13/`; the 44 cells and the 78 pairs:
`../../results/confirmation.csv` and `pairs.csv`.

**Two stages.** R10 and the Llama-3.2-1B job of R11 run every missing gate of
the full grid. The other `hard_ot` jobs of R11 and all jobs of R12 and R13 run
gamma = 0.01, 0.03 and 0.1 at every position and then gamma = 0.2, 0.5 and 1
(`stage2/`) at the three positions with the lowest mean loss change in the
first stage, and for `hard_ot` and `naive` in GPT-2 Large also at the positions
where `copy_next` already had the full grid. Of the 44 screens that had the full
grid at every position before R11, these two stages would have found the best
cell in 43, and in the other one a reduction of 0.132 % of the base loss instead
of 0.133 % (`review/r11/check_two_stage.py`).

**Checks recorded by the jobs** (`run_meta.json`). The base loss equals the
stored one of the same model and pool exactly, where one is stored; in R10-R13
`gamma = 0` is bit-exact and a block built twice has the same state hash. One
NVIDIA H100 per job, float32, PyTorch 2.14.1, Transformers 4.57.6; 23.4
GPU-hours in all.

**Plans.** By our records each plan was written before its runs, that of R14
before R12 and R13 had finished. The plans and the code were committed after the
runs, so nothing public dates them earlier than the jobs. What ties them to the
runs is the SHA-256 that every job recorded (`run_meta.json`; for R14 also
`oos.json`): of the plan, the runner, the constructions, the pool and the shared
modules, and for R14 of the list of cells. The files here have these hashes. The
shared modules are `r8_constructions.py` as it stands here and `otdepth.py` of
tag `v2.2`, which differs from the present one only in its measurement of
latency.

## Files

Paths start at `ot_depth_runs/`; `r1x` stands for `r10` to `r14`.

| File | What |
|---|---|
| `review/r1x/PLAN.md` | the plan |
| `r1x_jobs.txt` | one line per job: model and revision, pool, time limit; for R10-R13 also the stored base loss, the construction, the positions and the gates, and for R11-R13 the second stage |
| `r1x.sbatch`, `r1x_submit.sh`, `r1x_preflight.py`, `r1x_collect.sh` | the job; submission; checks on the login node before it; collection of the outputs |
| `review/r1x/INPUTS.sha256`, `review/r1x/INPUTS_otbli.sha256` | the files and hashes that every job checks when it starts |
| `run_screen_r10.py` | the runner of R10-R13. `review/r10/make_run_screen_r10.py` writes it from `run_screen_r8.py` and lists every difference |
| `r10_constructions.py` | the four constructions, for every architecture |
| `review/r10/coverage.py`, `review/r11/coverage_r11.py`, `review/r12/coverage_r12.py`, `review/r13/coverage_r13.py` | the grid points that earlier screens hold; write the job lists and check that no job repeats one of them |
| `oos_r14.py` | the evaluation of R14: rebuilds each block, checks its state hash and evaluates it on 40 batches |
| `r14_cells.json` | the 44 cells of R14, with their in-sample loss change, their selection pool and, where the screen recorded one, the state hash of the block |
| `review/r14/table_r14.py` | the script that chose the cells |
| `review/r1x/r1x_results.tgz` | the outputs and logs |
| `test_r10.py`, `review/r10/outputs/` | tests of this code on small random models, written on 28 December 2026, and their output |
| `review/r11/check_two_stage.py`, `review/r11/outputs/` | the check of the two stages on the screens that had the full grid, and its output |

**Tests.** The plans of R10, R12 and R13 cite tests on small random models that
ran before the jobs (`review/r1x/tests`). They are not in the repository.
`test_r10.py` was written after the runs and checks the same statements: on
small GPT-2, GPT-NeoX and Llama models the runner gives, number for number, the
records of `run_screen.py` and `run_screen_r8.py`, also when the rule keeps a
gate (`J` without its penalty terms); a list of gates gives the records of the
full grid; gamma = 0 is bit-exact and a second build has the same state hash; the
second stage takes the positions that its rule names; and `oos_r14.py` gives the
records of a full screen of the confirmation pool. All pass, with the
`otdepth.py` of tag `v2.2`, which the jobs used, and with the present one.

**Named in these files but not in the repository:** those earlier tests, the
first table of R11 with its script (`review/r11/table_r11.py`), and two more
scripts that `table_r14.py` imports
(`review/r10/table_r10.py`, `review/latency_extra/ceff_corrected.py`, with its
`ceff_corrected.json`). `table_r14.py` therefore does not run here.
`results/make_results.py` finds the best cell of each construction from the
stored records by the same rule (`results/constructions.csv`), and these are the
44 cells of `r14_cells.json`. The `C_eff` of the paper is in `results/ceff.csv`.

**To repeat a run:** of the pools that these runs read only pool A is committed
(`PROVENANCE.md`, `make_heldout_pools.sh` and `pools_r8/manifest.json` say how
the others were built). `INPUTS.sha256` expects the `otdepth.py` of tag `v2.2`;
from the root of the repository, `git checkout v2.2 -- ot_depth_runs/otdepth.py`
restores it. Then, on a login node with Slurm and from `ot_depth_runs/`:
`bash r10_submit.sh`, and later `bash r10_collect.sh`; the same for the other
runs.

## Outputs

Each folder holds one archive with the outputs of its jobs as they were
written: `runs/r1x/<job>/` (`run_meta.json`, and per construction
`summary.json`, `screen.csv`, `screen.npz`, `screen_records.json`; for R14
`oos.json` and `oos_per_batch.npz`) and the job logs in `logs/`.

| Archive | sha256 |
|---|---|
| `review/r10/r10_results.tgz` | `886f3741bc6260dbc81f1af9d34330743ae0f7722551686aa66c910716e877d5` |
| `review/r11/r11_results.tgz` | `ab91add62b3749cffad036cad01674e2694dad32eb649947f1b0d5e46cf8e04f` |
| `review/r12/r12_results.tgz` | `ec2f7b8d162d9a51ebf675548b45dca82bfe27df766062c4aec7ba1640438b56` |
| `review/r13/r13_results.tgz` | `d323a4ed32f5632a2655b72e6e5d78bdcd53d4a059e79c7065b17f7352274a47` |
| `review/r14/r14_results.tgz` | `329b824cc7312cef9a32685c738961215e6310787780f233ddf460a04aaf0097` |

`python3 -I results/make_results.py` reads the archives directly. To unpack
one: `mkdir -p <dir> && tar xzf review/r10/r10_results.tgz -C <dir>`.
