#!/bin/bash
#SBATCH --job-name=r13
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R13 (review/r13/PLAN.md): one line of r13_jobs.txt per job, i.e. one screen
# (model, pool) and one construction, only cells that no stored screen holds.
# The runner and the constructions are those of R10. Submitted by
# r13_submit.sh from ot_depth_runs/, which sets the job name and time limit:
#   sbatch r13.sbatch TAG MODEL REVISION SEL_POOL SEL_TAG L0 ARM POSITIONS GAMMAS STAGE2
# Stage 1 runs GAMMAS at POSITIONS. STAGE2 is '-' or K:EXTRA:GAMMAS2: the job
# then runs GAMMAS2 at the K positions of stage 1 with the lowest minimum, over
# the stage-1 gates, of the mean loss change (R2's rule; none if every minimum
# is >= 0) and at the positions EXTRA (EXTRA '-': none). The job runs offline and writes only new
# files under runs/r13/<TAG> (stage 2 in runs/r13/<TAG>/stage2).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source r8_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes never contact the Hub
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

[ $# -eq 10 ] || { echo "usage: sbatch r13.sbatch TAG MODEL REVISION SEL_POOL SEL_TAG L0 ARM POSITIONS GAMMAS STAGE2"; exit 2; }
TAG=$1; MODEL=$2; REV=$3; SEL=$4; SELTAG=$5; L0=$6; ARM=$7; POS=$8; GAM=$9; STAGE2=${10}
OUT=runs/r13/$TAG
GRID=(--grid full)
if [ "$GAM" != full ]; then GRID=(--gammas "$GAM"); fi
# Empty in every run. Set only to test this script on a CPU with small models
# (review/r13/tests), e.g. "--device cpu --batch-seqs 2 --seq-len 128".
EXTRA=${R13_TEST_ARGS:-}
[ -z "$EXTRA" ] || echo "!!! TEST RUN, extra arguments: $EXTRA"

sha256sum -c --quiet review/r13/INPUTS.sha256      # plan, code and pools unchanged
( cd "$HOME/otbli" && sha256sum -c --quiet "$SLURM_SUBMIT_DIR/review/r13/INPUTS_otbli.sha256" )
if [ -e "$OUT" ]; then
    echo "!!! $OUT exists; nothing is overwritten (rename it, or submit with R13_SUFFIX=_b)"
    exit 3
fi
git rev-parse HEAD 2>/dev/null || echo "git: not a repository on this host"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "R13 $TAG: model=$MODEL@$REV arm=$ARM positions=$POS gammas=$GAM pool=$SEL stage2=$STAGE2"
python3 - "$MODEL" "$REV" <<'PY'   # the commit that REV resolves to in the cache
import sys
import otdepth as od
from huggingface_hub import snapshot_download
repo = od.MODELS.get(sys.argv[1], sys.argv[1])
snap = snapshot_download(repo, revision=sys.argv[2], local_files_only=True)
print(f"model snapshot: {repo}@{sys.argv[2]} -> commit {snap.rstrip('/').split('/')[-1]}")
PY
date -u +"start %Y-%m-%dT%H:%M:%SZ"

python3 run_screen_r10.py --model-key "$MODEL" --revision "$REV" --arms "$ARM" \
    --pool "$SEL" --pool-tag "$SELTAG" --n-batches 25 "${GRID[@]}" \
    --positions "$POS" --refine-top 0 --no-lock \
    --expect-L0 "$L0" --plan review/r13/PLAN.md --out "$OUT" $EXTRA

if [ "$STAGE2" != "-" ]; then
    IFS=: read -r K2 EXTRA2 GAM2 <<< "$STAGE2"
    POS2=$(python3 - "$OUT/$ARM/summary.json" "$K2" "$EXTRA2" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
k = int(sys.argv[2])
extra = [] if sys.argv[3] in ("", "-") else [int(x) for x in sys.argv[3].split(",")]
# R2's rule: per position, the minimum over the stage-1 gates (gamma > 0) of the
# mean loss change on the selection batches; the k lowest, none if all are >= 0
score = {int(i): min(r["dL_raw"] for g, r in d.items() if float(g) > 0)
         for i, d in s["records"].items()}
top = sorted(score, key=lambda i: (score[i], i))[:k] if min(score.values()) < 0 else []
for i in sorted(top, key=lambda i: (score[i], i)):
    print(f"stage-1 minimum at position {i}: {score[i]:+.4e}", file=sys.stderr)
print(",".join(map(str, sorted(set(top) | set(extra)))))
PY
)
    echo "R13 $TAG stage 2: positions=$POS2 (the $K2 best of stage 1, and ${EXTRA2:--}) gammas=$GAM2"
    if [ -n "$POS2" ]; then
        python3 run_screen_r10.py --model-key "$MODEL" --revision "$REV" --arms "$ARM" \
            --pool "$SEL" --pool-tag "$SELTAG" --n-batches 25 --gammas "$GAM2" \
            --positions "$POS2" --refine-top 0 --no-lock \
            --expect-L0 "$L0" --plan review/r13/PLAN.md --out "$OUT/stage2" $EXTRA
    fi
fi

date -u +"end %Y-%m-%dT%H:%M:%SZ"
echo "=== R13 DONE: $TAG ==="
