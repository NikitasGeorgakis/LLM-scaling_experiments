#!/bin/bash
#SBATCH --job-name=r8_oos
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R8 (review/r8/PLAN.md). Submit from ot_depth_runs/ on branch reruns-2026-11.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source r8_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes never contact the Hub
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
test -n "${R8_REV:-}" || { echo "no pinned revision: run prefetch_r8.py first"; exit 2; }
sha256sum -c --quiet review/r8/INPUTS.sha256      # plan, code and pools unchanged
git rev-parse HEAD 2>/dev/null || echo "git: not a repository on this host"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
date -u +"start %Y-%m-%dT%H:%M:%SZ"

python3 r8_oos.py --model-key "$R8_MODEL" --revision "$R8_REV" \
    --pool pools_r8/L_conf.jsonl --pool-tag fwe_conf --n-batches 40 \
    --screen-dirs runs/r8/fwe_sel_otdus,runs/r8/fwe_sel_ours \
    --extra-gammas 1.0 --boot 10000 \
    --out runs/r8/fwe_conf

date -u +"end %Y-%m-%dT%H:%M:%SZ"
