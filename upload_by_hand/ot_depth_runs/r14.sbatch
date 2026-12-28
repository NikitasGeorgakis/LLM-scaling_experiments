#!/bin/bash
#SBATCH --job-name=r14
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R14 (review/r14/PLAN.md): one line of r14_jobs.txt per job, i.e. one model
# and one confirmation pool; the cells are those of the job in r14_cells.json.
# Submitted by r14_submit.sh from ot_depth_runs/, which sets the job name and
# time limit:
#   sbatch r14.sbatch TAG JOB MODEL REVISION POOL POOL_TAG
# JOB is the job's name in r14_cells.json; TAG is JOB with the optional suffix
# (R14_SUFFIX). The job runs offline and writes only new files under
# runs/r14/<TAG>.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source r8_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes never contact the Hub
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

[ $# -eq 6 ] || { echo "usage: sbatch r14.sbatch TAG JOB MODEL REVISION POOL POOL_TAG"; exit 2; }
TAG=$1; JOB=$2; MODEL=$3; REV=$4; POOL=$5; PTAG=$6
OUT=runs/r14/$TAG
# Empty in every run. Set only to test this script on a CPU with small models
# (review/r14/tests), e.g. "--device cpu --batch-seqs 2 --seq-len 128".
EXTRA=${R14_TEST_ARGS:-}
[ -z "$EXTRA" ] || echo "!!! TEST RUN, extra arguments: $EXTRA"

sha256sum -c --quiet review/r14/INPUTS.sha256      # plan, cells, code and pools unchanged
( cd "$HOME/otbli" && sha256sum -c --quiet "$SLURM_SUBMIT_DIR/review/r14/INPUTS_otbli.sha256" )
if [ -e "$OUT" ]; then
    echo "!!! $OUT exists; nothing is overwritten (rename it, or submit with R14_SUFFIX=_b)"
    exit 3
fi
git rev-parse HEAD 2>/dev/null || echo "git: not a repository on this host"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "R14 $TAG: model=$MODEL@$REV confirmation pool=$POOL ($PTAG)"
python3 - "$MODEL" "$REV" <<'PY'   # the commit that REV resolves to in the cache
import sys
import otdepth as od
from huggingface_hub import snapshot_download
repo = od.MODELS.get(sys.argv[1], sys.argv[1])
snap = snapshot_download(repo, revision=sys.argv[2], local_files_only=True)
print(f"model snapshot: {repo}@{sys.argv[2]} -> commit {snap.rstrip('/').split('/')[-1]}")
PY
date -u +"start %Y-%m-%dT%H:%M:%SZ"

python3 oos_r14.py --model-key "$MODEL" --revision "$REV" --pool "$POOL" \
    --pool-tag "$PTAG" --n-batches 40 --cells r14_cells.json --job "$JOB" \
    --plan review/r14/PLAN.md --out "$OUT" $EXTRA

date -u +"end %Y-%m-%dT%H:%M:%SZ"
echo "=== R14 DONE: $TAG ==="
