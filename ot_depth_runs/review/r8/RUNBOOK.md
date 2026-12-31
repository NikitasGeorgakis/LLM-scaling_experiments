# R8: how it was run

To check the recorded results offline, skip to Section 6. To rerun the model,
start with the [export instructions on main](../../../README.md#reproducing)
using `run=r8`. Follow this page in the same Bash session from
`$work/ot_depth_runs`. The export uses the original plan at `542a1ca`.
The copy on `main` contains editorial revisions.

## 1. Environment and tests

Adapt the cluster paths in the exported `r8_env.sh` and the Slurm options
if needed. Keep the pinned model revision and the hash checks in place.

    source r8_env.sh
    pip install pot==0.9.5 pyarrow
    python3 test_r8.py                     # CPU, a few minutes; ends with ALL R8 TESTS PASSED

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
    python3 prefetch_r8.py --revision "$R8_REV" --check-only
    python3 prefetch_r8.py --revision "$R8_REV" --manifest "$work/model-local.json"
    pool_rev=$(python3 -c 'import json; print(json.load(open("pools_r8/manifest.json"))["revision"])')
    python3 make_pools_r8.py --revision "$pool_rev" --pool L_sel=1500 --pool L_conf=1500 --out "$work/fwe"
    cp -n "$work"/fwe/L_{sel,conf}.jsonl pools_r8/
    bash make_heldout_pools.sh

`r8_env.sh` reads `R8_REV` from `review/r8/r8_manifest.json`. Keep this
file intact. A fresh manifest includes a new timestamp even for identical
weights, and R9–R14 check the original file hash. The separate output
directory also preserves the dataset manifest. If all required weights and
tokenizers are cached and the three JSONL inputs are already staged,
skip the downloads and proceed to verification.

## 4. Verify inputs

Copy the original checks into the fresh export. If you have changed the
cluster paths, update only the `r8_env.sh` digest in the exported copy
before checking and document that local change.

    cp -n "$work/original.sha256" review/r8/INPUTS.sha256
    sha256sum -c review/r8/INPUTS.sha256

Each job repeats the check before starting. The model jobs run offline.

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

Run from `ot_depth_runs/` on `main` to reproduce the paper from stored
records with NumPy and no model download. The current script reads the
corrected cost from `results/ceff.csv`. The older script at `542a1ca`
uses the original timing estimates. For a fresh run, stay in the export
after the jobs finish and set `analysis="$project/ot_depth_runs"` in
place of the first line below.

    analysis=$PWD
    out=$(mktemp -d)
    python3 -B "$analysis/review/r8/analyze_r8.py" \
        --screen-dirs runs/r8/fwe_sel_otdus,runs/r8/fwe_sel_ours \
        --oos-dir runs/r8/fwe_conf --pile-dir runs/r8/pile_H \
        --preflight review/r8/preflight.json --out "$out"
    echo "$out"

The locked blocks (`*.pt`, about 240 MB each) are needed to run confirmation
on the model. They are generated during screening and are unnecessary
for this analysis.
