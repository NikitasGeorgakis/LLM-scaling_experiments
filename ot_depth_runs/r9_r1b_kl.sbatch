#!/bin/bash
#SBATCH --job-name=r9_r1b_kl
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R9c (review/r9/PLAN.md, item 3). Submit from ot_depth_runs/: sbatch r9_r1b_kl.sbatch
# copy_next at position 34 of GPT-2 Large. C: R1b's single gate, 40 batches,
# C_eff as run (0.018593851800723774, as in R1's records). A, D, E: every gate of R1, 25 batches.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source r8_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
sha256sum -c --quiet review/r9/INPUTS.sha256
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
date -u +"start %Y-%m-%dT%H:%M:%SZ"
python3 r9_r1b_kl.py --pool pools/C_final.jsonl --n-batches 40 --gammas 0.1 \
    --ceff 0.018593851800723774 --ref-final runs/r1b_final/final.json \
    --locked runs/r1b_locked/copy_next.pt --tag C_r1b --out runs/r9/r1b_kl
for P in A D E; do
    case $P in A) POOL=pools/pool_A.jsonl ;; D) POOL=pools/D_sel.jsonl ;; E) POOL=pools/E_sel.jsonl ;; esac
    python3 r9_r1b_kl.py --pool "$POOL" --n-batches 25 --gammas r1 \
        --ref-summary runs/r1_copy_next_p34_$P/summary.json \
        --ref-npz runs/r1_copy_next_p34_$P/screen.npz --tag ${P}_r1 --out runs/r9/r1b_kl
done
date -u +"end %Y-%m-%dT%H:%M:%SZ"
