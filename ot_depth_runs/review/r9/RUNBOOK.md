# R9: how it was run

What R9 is and why: `PLAN.md`. What was run when, and the results: `README.md`.
Run everything from `ot_depth_runs/`. To repeat R9 with the code that made it,
check out `542a1ca` (*Reproducing* in the top-level `README.md`): with a later
version of `otdepth.py` the input check below stops.

The plan on `main` is an edited reading copy. The input manifest
checks the original plan at the revision above. Do not regenerate
the manifest from this reading copy.

## 1. Inputs and tests (login node)

R9 reads pools and stored runs of the earlier experiments. Put them where the
lists expect them, under `pools/`, `pools_heldout/`, `pools_r8/` and `runs/`:

    cp -r review/r1/runs/* runs/
    tar xzf review/r2/r2_results.tgz runs
    tar xzf review/r4b_r1b/r4b_r1b_results.tgz runs

The pools that are not in the repository are rebuilt with the commands of
`RUNBOOK.md` (Section 4), `make_heldout_pools.sh` and `make_pools_r8.py`.

    bash r9_inputs.sh                                      # OK: 30 inputs match the repository
    source r8_env.sh
    OMP_NUM_THREADS=2 python3 test_r9.py                   # CPU, a few minutes; ends with ALL R9 TESTS PASSED

`r9_inputs.sh` compares the inputs with `EXPECTED.sha256` and writes
`INPUTS.sha256`, which every job checks before it starts. The models must be in
the cache (`HF_HOME`), because the jobs run offline.

## 2. The four items

| Item | Command | Time | Output |
|---|---|---|---|
| 1 | `bash r9_perm_submit.sh` (four jobs) | 5 to 26 min each on one H100 | `runs/r9/perm/` |
| 2 | `sbatch r9_r8pos6.sbatch` | 50 min on one H100 | `runs/r9/r8pos6/` |
| 3 | `sbatch r9_r1b_kl.sbatch` | 14 min on one H100 | `runs/r9/r1b_kl/` |
| 4 | `bash r9_pool_tokens.sh` | login node, no GPU, needs the network | `runs/r9/pool_tokens/`, `review/r9/pool_doc_subsets.json` |

The logs are `logs/r9_*`. The analysis scripts are in `analysis/`.
