# R8: how it was run

What R8 is and why: `PLAN.md`. Its results: `results/r8_report.md`,
`analysis/README.md`. Run everything from `ot_depth_runs/`. To repeat R8 with
the code that made it, check out `542a1ca` (*Reproducing* in the top-level
`README.md`).

The plan on `main` is an edited reading copy. The input manifest
checks the original plan at the revision above. Do not regenerate
the manifest from this reading copy.

## 1. Environment and tests

    source r8_env.sh                       # environment, model cache, place of the token
    pip install pot==0.9.5 pyarrow
    python3 test_r8.py                     # CPU, a few minutes; ends with ALL R8 TESTS PASSED

`r8_env.sh` holds the paths of the cluster (Kuma, EPFL). On another machine
change them, and the `#SBATCH` lines of the job scripts.

## 2. Access to the model

`meta-llama/Llama-3.2-1B` is gated. Accept its licence on the Hugging Face page
of the model, then log in on the login node with a read-only token:

    unset HF_HOME HF_TOKEN                 # so that the token is stored in $HOME, not on the scratch disk
    python3 -c "from huggingface_hub import login; login(add_to_git_credential=False)"
    chmod 600 ~/.cache/huggingface/token

Only step 3 uses the token; the jobs run offline. Never put a token in a file
of the repository.

## 3. Model and pools (login node, needs the network)

    source r8_env.sh
    python3 prefetch_r8.py --check-only    # is access granted?
    python3 prefetch_r8.py                 # downloads the model, checks it, writes r8_manifest.json
    python3 make_pools_r8.py --pool L_sel=1500 --pool L_conf=1500 --out pools_r8

Both scripts resolve `main` to a commit and record it. To get what the runs
used, pass `--revision` with the commit in `r8_manifest.json` (model) or in
`pools_r8/manifest.json` (FineWeb-Edu). The screen on Pile validation text also
needs `pools_heldout/H_sel.jsonl` (`make_heldout_pools.sh`).

## 4. List of the inputs

    sha256sum review/r8/PLAN.md otdepth.py r8_constructions.py run_screen_r8.py \
        r8_oos.py r8_preflight.py r8_env.sh pools_r8/L_sel.jsonl \
        pools_r8/L_conf.jsonl pools_heldout/H_sel.jsonl > review/r8/INPUTS.sha256

Every job checks this list first and stops if a file differs. The list in the
repository is the one of the runs of 9 December 2026; write it again only if
an input has to change, for example the paths in `r8_env.sh`.

## 5. Jobs

| Job | Time on one H100 |
|---|---|
| `r8_preflight.sbatch`: checks V0-V5 on the real model; the log ends with `PREFLIGHT PASSED` | 3 min |
| `r8_screen_otdus.sbatch`: the two OT-DUS arms | 1 h 37 min |
| `r8_screen_ours.sbatch`: `barycenter`, `naive`, `copy_next` | 2 h 28 min |
| `r8_oos.sbatch`: the selected cells on the confirmation pool | 8 min |
| `r8_pile.sbatch`: the screen on Pile validation text (exploratory) | 3 h 23 min |

    sbatch r8_preflight.sbatch             # wait for it and read its log
    j1=$(sbatch --parsable r8_screen_otdus.sbatch)
    j2=$(sbatch --parsable r8_screen_ours.sbatch)
    sbatch --dependency=afterok:$j1:$j2 r8_oos.sbatch
    sbatch r8_pile.sbatch

## 6. Analysis (CPU)

    python3 review/r8/analyze_r8.py \
        --screen-dirs runs/r8/fwe_sel_otdus,runs/r8/fwe_sel_ours \
        --oos-dir runs/r8/fwe_conf --pile-dir runs/r8/pile_H \
        --preflight review/r8/preflight.json --out review/r8/results

The locked blocks (`*.pt`, about 240 MB each) are not in the repository.
