#!/bin/bash
# R9a: one GPU job per model (review/r9/PLAN.md, item 1).
# From ot_depth_runs/:   bash r9_perm_submit.sh
set -euo pipefail
cd "$(dirname "$0")"
source r8_env.sh
test -n "${R8_REV:-}" || { echo "no pinned Llama revision (review/r8/r8_manifest.json)"; exit 2; }
mkdir -p logs
sbatch --job-name=r9_perm_gpt2 r9_perm.sbatch --model-key gpt2-large \
    --positions 11,16 --pool pools/pool_A.jsonl \
    --ref-npz runs/r2_e5_poolA/screen.npz --ref-summary runs/r2_e5_poolA/summary.json \
    --out runs/r9/perm/gpt2-large
sbatch --job-name=r9_perm_p14b r9_perm.sbatch --model-key pythia-1.4b \
    --positions 2 --pool pools/pool_A.jsonl \
    --ref-npz runs/r2_e2_pythia-1.4b/screen.npz --ref-summary runs/r2_e2_pythia-1.4b/summary.json \
    --out runs/r9/perm/pythia-1.4b
sbatch --job-name=r9_perm_p410m r9_perm.sbatch --model-key pythia-410m \
    --positions 5 --pool pools/pool_A.jsonl \
    --ref-npz runs/r2_e2_pythia-410m/screen.npz --ref-summary runs/r2_e2_pythia-410m/summary.json \
    --out runs/r9/perm/pythia-410m
sbatch --job-name=r9_perm_llama r9_perm.sbatch --model-key "$R8_MODEL" --revision "$R8_REV" \
    --positions 12,7 --pool pools_r8/L_sel.jsonl \
    --ref-npz runs/r8/fwe_sel_ours/barycenter/screen.npz \
    --ref-summary runs/r8/fwe_sel_ours/barycenter/summary.json \
    --out runs/r9/perm/llama-3.2-1b
squeue -u "$USER"
