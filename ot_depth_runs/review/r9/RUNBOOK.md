# R9: how it was run

Start with the [export instructions on main](../../../README.md#reproducing)
using `run=r9`. Follow this page in the same Bash session from
`$work/ot_depth_runs`. R9 checks its original plan and the R8 screen records.
Use a fresh export with the archived R8 results even if you reran R8.

## 1. Inputs and tests (login node)

R9 reads pools and stored runs of the earlier experiments. Put them where the
lists expect them, under `pools/`, `pools_heldout/`, `pools_r8/` and `runs/`:

    cp -rn review/r1/runs/* runs/
    tar xzkf review/r2/r2_results.tgz runs
    tar xzkf review/r4b_r1b/r4b_r1b_results.tgz runs

Stage the missing pool files listed in `review/r9/EXPECTED.sha256`.
For FineWeb-Edu and Pile validation, use [R8 §3](../r8/RUNBOOK.md#3-model-and-pools-login-node-needs-the-network)
in this export. For C, D and E, the following step requires network
access unless these pools have already been staged.

    python3 make_pools.py --source hf:monology/pile-uncopyrighted:train --skip-docs 900 \
        --pool C_final=3000 --pool D_sel=1500 --pool E_sel=1500 --out "$work/pile"
    cp -n "$work"/pile/{C_final,D_sel,E_sel}.jsonl pools/

Keep the archived digests and change only the absolute path of the
configuration file. If you adapt cluster paths or Slurm directives, update
only their entries in the exported checklists before checking. Document
these local changes and retain the original lists for comparison.

    sha256sum -c review/r9/EXPECTED.sha256
    sed "s|  .*/otbli/otbli/config.py$|  $HOME/otbli/otbli/config.py|" \
        "$work/original.sha256" > review/r9/INPUTS.sha256
    sha256sum -c review/r9/INPUTS.sha256
    source r8_env.sh
    OMP_NUM_THREADS=2 python3 test_r9.py

The GPU jobs check the staged list and require all models in the cache
(`HF_HOME`). The script `r9_inputs.sh` originally generated this list.
Replaying the checks above preserves the original digests.

## 2. The four items

| Item | Command | Time | Output |
|---|---|---|---|
| 1 | `bash r9_perm_submit.sh` (four jobs) | 5 to 26 min each on one H100 | `runs/r9/perm/` |
| 2 | `sbatch r9_r8pos6.sbatch` | 50 min on one H100 | `runs/r9/r8pos6/` |
| 3 | `sbatch r9_r1b_kl.sbatch` | 14 min on one H100 | `runs/r9/r1b_kl/` |
| 4 | `bash r9_pool_tokens.sh` | login node, no GPU, offline with archived labels and cached tokenizers | `runs/r9/pool_tokens/`, `review/r9/pool_doc_subsets.json` |

The logs are `logs/r9_*`. The analysis scripts are in `analysis/`.
