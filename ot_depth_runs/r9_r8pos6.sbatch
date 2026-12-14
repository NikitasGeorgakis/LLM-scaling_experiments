#!/bin/bash
#SBATCH --job-name=r9_r8pos6
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R9b (review/r9/PLAN.md, item 2). Submit from ot_depth_runs/: sbatch r9_r8pos6.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source r8_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
test -n "${R8_REV:-}" || { echo "no pinned revision"; exit 2; }
sha256sum -c --quiet review/r9/INPUTS.sha256
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
date -u +"start %Y-%m-%dT%H:%M:%SZ"
python3 r9_r8pos6.py --model-key "$R8_MODEL" --revision "$R8_REV" \
    --pool pools_r8/L_sel.jsonl --n-batches 25 --r8-dir runs/r8/fwe_sel_otdus \
    --repro-position 6 --stable-eval-positions 6 --stable-diag-positions 0,5,6,14 \
    --half-positions all --out runs/r9/r8pos6
date -u +"end %Y-%m-%dT%H:%M:%SZ"
