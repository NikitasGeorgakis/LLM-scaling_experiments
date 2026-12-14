#!/bin/bash
#SBATCH --job-name=r9_perm
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R9a (review/r9/PLAN.md). Submitted by r9_perm_submit.sh from ot_depth_runs/;
# the arguments are passed to r9_perm.py.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source r8_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes never contact the Hub
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
sha256sum -c --quiet review/r9/INPUTS.sha256      # code, pools and stored runs unchanged
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
date -u +"start %Y-%m-%dT%H:%M:%SZ"
python3 r9_perm.py "$@"
date -u +"end %Y-%m-%dT%H:%M:%SZ"
