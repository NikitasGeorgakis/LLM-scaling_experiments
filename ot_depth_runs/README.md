# Extended pipeline

Code, job scripts, logs and records of the runs that the paper makes with the
extended pipeline: the small-gate screens (E2-E5, E7 and the trajectory test
T), E1, the positive controls, the re-runs (R1-R5, R1b, R4b) and R8-R14. E6
(downstream accuracy) was run with the reference pipeline, `../otbli/`.

The table *Where each result lives* in the top-level `README.md` gives the
files behind each result of the paper. To read the numbers, start with
`results/README.md`.

## Folders

| Path | What |
|---|---|
| `results/` | `C_eff`, `J`, feasibility and verdict of every grid point of every screen, computed from the stored records |
| `runs/`, `logs/` | records and logs of the calibration, E2-E5, E7, T, R8, R9 and the latency of one block, as the jobs wrote them (exception: `runs/e5_maxt/`, see below) |
| `review/` | one folder for each later run (`r1` to `r14`): plan or readme, the outputs as an archive, analysis; `review/stats/` holds the CPU-only checks, `review/versions/` the versions of the models and corpora |
| `pools/`, `pools_r8/`, `PROVENANCE.md` | evaluation texts, manifests with SHA-256, and how each pool was built |
| `figures/` | the scripts of the figures (`make_price_figure.py` for Figure 3, `make_r8_figure.py` for Figure 7, `make_figures.py` for the others) and the data of Figures 1, 2 and 4-6 |
| `third_party/OpT-DeUS/` | functions of the code released with OT-DUS, with their licence |

## Code

| Files | What |
|---|---|
| `otdepth.py` | the library: models, pools, constructions, gated insertion, losses, `C_eff`, the selection rule (`select_gamma`), bootstrap intervals |
| `run_screen.py` | one construction over positions and gates, with refinement and confirmation (calibration, E2-E5, E7, T, R1-R4, R4b) |
| `build_locked_gpt2.py`, `run_final_pool.py` | E1: the rule at (F12,F13), then one evaluation of what it retains on an untouched pool; the second also evaluates the candidate of R1b, which `lock_fixed.py` builds |
| `run_maxt.py` | E5: max-t test over positions and gates; agreement of the profiles between pools |
| `prereg_trajectory_test.py` | the test of `preregistration_trajectory.md` |
| `positive_control.py`, `positive_control_extended.py` | the smallest loss reduction at which the selection code keeps a gate |
| `measure_latency.py` | latency of one block, for `C_eff` (R2, `latency_extra.sbatch`) |
| [`otdus/`](otdus/README.md) | Cao et al., Algorithm 1 initialization and tests for simultaneous insertions |
| `r8_*`, `run_screen_r8.py` | R8 single-block ablations and the V2 identity check |
| `r9_*` | R9 |
| `run_screen_r10.py`, `r10_constructions.py`, `r10*` to `r13*` | R10-R13 |
| `oos_r14.py`, `r14*` | R14 |
| `export_pools_jsonl.py`, `pad_pools.py`, `make_pools.py`, `make_wikitext_pool.py`, `make_heldout_pools.sh`, `make_pools_r8.py` | build the pools (`PROVENANCE.md`) |
| `pool_components.py`, `pool_A_components.py`, `pool_components_r4b.sh` | composition of the pools by Pile subset |
| `prefetch_r2.py`, `prefetch_r8.py`, `prefetch_latency.py` | download the models before a job |
| `test_*.py` | tests on small random models: CPU only, no downloads |

The constants of the selection rule are read from one place, `GateConfig` in
`~/otbli/otbli/config.py`. Before running anything, make `~/otbli` point to the
`otbli/` folder of this repository (`RUNBOOK.md`, Section 2).

## Conventions

- Position `i` is the 0-indexed block to the left of the insertion. The pair is
  (F_{i+1}, F_{i+2}); position 11 is (F12,F13).
- Gates: the small grid is {0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1}; the
  full grid adds 0.2, 0.5 and 1.
- A screen evaluates the first 25 batches of 8 x 1024 tokens of its pool, a
  confirmation the first 40 of a disjoint pool. Intervals come from a paired
  bootstrap over batches, with 2,000 and 10,000 resamples.
- The archived screens used float32 model weights. R9 recomputed selected
  transport plans in float64 before casting them to float32 for fusion.
  The separate `otdus/` initializer computes transport and fusion in float64
  and casts the new weights to the model dtype.

## How E1-E7 and T were run

| Run | What | Pool | Job script | Log |
|---|---|---|---|---|
| Calibration | GPT-2 Large, `barycenter`, position 11 (`runs/calibration_gpt2_v2/`) | A, 200 records | command in `RUNBOOK.md` | - |
| E1 | GPT-2 Large, four constructions at (F12,F13), full grid | A, then C | `r5_e1.sbatch` (E1 repeated as R5, with its output kept) | in `review/r345/r345_results.tgz` |
| E2 | Pythia-410m, 1b, 1.4b and 2.8b, `barycenter` | A | `e2.sbatch` | `logs/otd-e2_4154926.out` |
| E3 | GPT-2 Large, `copy_next` and `hard_ot` | A, 200 records | `e3.sbatch` | `logs/otd-e3_4154618.out` |
| E4 | Pythia-1.4b at nine checkpoints, `barycenter` | A | `e4.sbatch` | `logs/otd-e4_4155801.out` |
| E5 | GPT-2 Large, `barycenter`; max-t test over the three pools | A, D, E | `e5.sbatch` | `logs/otd-e5_4155802.out` |
| E6 | downstream accuracy, reference pipeline | benchmarks | `../otbli/slurm/kuma_task_gate.sbatch` | `../otbli/logs/` |
| E7 | GPT-2 Large, `barycenter` | OpenWebText; WikiText-103 | `e7.sbatch`; `e7_wikitext.sbatch` | `logs/otd-e7_4161319.out`; `logs/otd-e7wiki_4161422.out` |
| T | Pythia-410m at nine checkpoints, `barycenter`; the test on their records | A | `e_prereg_410m.sbatch` | `logs/otd-prereg410m_4161482.out`, `prereg_trajectory_test_output.txt` |

E2-E5, E7 and T screened every position on the small grid. No gate was kept,
so no confirmation was run: this pipeline never evaluated pool B, and E1 had no
candidate to evaluate on pool C.

The job of E5 ran `run_maxt.py` with 10,000 resamples, too few for its counts not to
depend on the seed. `runs/e5_maxt/maxt_report.json` was computed again in December
2026 from the same records, with 10,000,000, now the default of the script. The log
of the job shows the first values.

Pool A has two versions. The first 200 records are the selection pool of the
reference pipeline, decoded to text; 150 records were added for tokenizers that
need more text (Pythia). GPT-2 Large reads the same tokens from both
(`PROVENANCE.md`, Section 2). `logs/otd-e2_4154883.out` is the attempt that
stopped, before any evaluation, because the 200 records were too few.

`runs/prereg410m_secondary_confirm/` is the secondary candidate of the plan of
T, as the first execution selected it: Pythia-410m at step 4000, position 7. Its
gate is 0, so there was nothing to confirm.

## Tests

    python3 test_smoke.py                      # the whole stack on tiny models, under a minute
    python3 test_ceff.py                       # the latency term of C_eff, seconds
    python3 test_r8.py                         # R8, a few minutes
    OMP_NUM_THREADS=2 python3 test_r9.py       # R9
    OMP_NUM_THREADS=1 python3 test_r10.py      # R10-R14, about fifteen minutes

They need PyTorch, Transformers and SciPy (`requirements.txt`) and the
`~/otbli` link; `test_r8.py` and `test_r9.py` also need POT (`pip install pot`).
