#!/bin/bash
#SBATCH --job-name=r10
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R10 (review/r10/PLAN.md): one line of r10_jobs.txt per job, i.e. one model
# and one construction, only the cells that no stored screen holds. Submitted
# by r10_submit.sh from ot_depth_runs/, which sets the job name and time limit:
#   sbatch r10.sbatch TAG MODEL REVISION SEL_POOL SEL_TAG L0 ARM POSITIONS GAMMAS
# The job runs offline and writes only new files under runs/r10/<TAG>.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source r8_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes never contact the Hub
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

[ $# -eq 9 ] || { echo "usage: sbatch r10.sbatch TAG MODEL REVISION SEL_POOL SEL_TAG L0 ARM POSITIONS GAMMAS"; exit 2; }
TAG=$1; MODEL=$2; REV=$3; SEL=$4; SELTAG=$5; L0=$6; ARM=$7; POS=$8; GAM=$9
OUT=runs/r10/$TAG
GRID=(--grid full)
if [ "$GAM" != full ]; then GRID=(--gammas "$GAM"); fi
# Empty in every run. Set only to test this script on a CPU with small models
# (review/r10/tests), e.g. "--device cpu --batch-seqs 2 --seq-len 128".
EXTRA=${R10_TEST_ARGS:-}
[ -z "$EXTRA" ] || echo "!!! TEST RUN, extra arguments: $EXTRA"

sha256sum -c --quiet review/r10/INPUTS.sha256      # plan, code and pools unchanged
( cd "$HOME/otbli" && sha256sum -c --quiet "$SLURM_SUBMIT_DIR/review/r10/INPUTS_otbli.sha256" )
if [ -e "$OUT" ]; then
    echo "!!! $OUT exists; nothing is overwritten (rename it, or submit with R10_SUFFIX=_b)"
    exit 3
fi
git rev-parse HEAD 2>/dev/null || echo "git: not a repository on this host"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "R10 $TAG: model=$MODEL@$REV arm=$ARM positions=$POS gammas=$GAM pool=$SEL"
date -u +"start %Y-%m-%dT%H:%M:%SZ"

python3 run_screen_r10.py --model-key "$MODEL" --revision "$REV" --arms "$ARM" \
    --pool "$SEL" --pool-tag "$SELTAG" --n-batches 25 "${GRID[@]}" \
    --positions "$POS" --refine-top 0 --no-lock \
    --expect-L0 "$L0" --out "$OUT" $EXTRA

date -u +"end %Y-%m-%dT%H:%M:%SZ"
echo "=== R10 DONE: $TAG ==="
