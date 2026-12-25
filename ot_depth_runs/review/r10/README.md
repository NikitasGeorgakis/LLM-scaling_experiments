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
where `copy_next` already had the full grid.

**Checks recorded by the jobs** (`run_meta.json`). The base loss equals the
stored one of the same model and pool exactly, where one is stored; in R10-R13
`gamma = 0` is bit-exact and a block built twice has the same state hash. One
NVIDIA H100 per job, float32, PyTorch 2.14.1, Transformers 4.57.6; 23.4
GPU-hours in all.

**Not in the repository yet:** the plans and the code of these runs
(`review/r10/PLAN.md` to `review/r14/PLAN.md`, `run_screen_r10.py`,
`r10_constructions.py`, `oos_r14.py`, `r14_cells.json` and the job scripts).
Every `run_meta.json` records the SHA-256 of the plan and the code it used.

## Files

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
