#!/bin/bash
# R11 (review/r11/PLAN.md): one GPU job per line of r11_jobs.txt, all
# submitted at once. The jobs do not depend on each other or on this terminal:
# once they are in the queue you can log out.
#
# From ot_depth_runs/ on a login node that has Slurm:
#     bash r11_submit.sh
# Options (environment variables):
#     ONLY=gpt2-large_H_hard_ot,llama-3.2-1b_H_hard_ot   only these jobs (tags of r11_jobs.txt)
#     MATCH=gpt2          only the jobs whose tag matches this pattern (grep -E)
#     R11_SUFFIX=_b       other output directory (runs/r11/<tag>_b)
#     DRY=1               print the sbatch commands, submit nothing
#     FETCH=0             do not download a model that is missing from the cache
set -euo pipefail
cd "$(dirname "$0")"
source r8_env.sh
ONLY=${ONLY:-}
MATCH=${MATCH:-}
SUF=${R11_SUFFIX:-}
DRY=${DRY:-0}
FETCH=${FETCH:-1}
if [ -n "$MATCH" ]; then
    [ -z "$ONLY" ] || { echo "set ONLY or MATCH, not both"; exit 2; }
    ONLY=$(grep -v '^#' r11_jobs.txt | awk 'NF {print $1}' | grep -E -- "$MATCH" | paste -sd, -) || true
    [ -n "$ONLY" ] || { echo "MATCH=$MATCH: no job of r11_jobs.txt matches"; exit 2; }
    echo "MATCH=$MATCH: $(echo "$ONLY" | tr ',' '\n' | wc -l) jobs"
fi

if [ "$DRY" != 1 ]; then
    command -v sbatch >/dev/null || { echo "no sbatch on $(hostname): use a login node that has Slurm (ssh kuma2)"; exit 2; }
fi
# Stops here, before anything is submitted, if a file, a model or a pool is
# missing. With FETCH=1 a model that the scratch clean-up removed from the
# cache is downloaded first (pinned revision); nothing is downloaded otherwise.
FETCH_ARG=""
if [ "$FETCH" = 1 ]; then FETCH_ARG=--fetch; fi
python3 r11_preflight.py $FETCH_ARG ${ONLY:+--only "$ONLY"} ${SUF:+--suffix "$SUF"}

mkdir -p logs runs/r11
n_jobs=0
while read -r TAG MODEL REV SEL SELTAG L0 ARM POS GAM MIN STAGE2; do
    case "$TAG" in ''|\#*) continue ;; esac
    if [ -n "$ONLY" ] && ! echo ",$ONLY," | grep -q ",$TAG,"; then continue; fi
    cmd=(sbatch --job-name="r11_$TAG$SUF" --time="$MIN"
         r11.sbatch "$TAG$SUF" "$MODEL" "$REV" "$SEL" "$SELTAG" "$L0" "$ARM" "$POS" "$GAM" "$STAGE2")
    if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
    n_jobs=$(( n_jobs + 1 ))
done < r11_jobs.txt
echo "=== R11: $n_jobs jobs ==="
if [ "$DRY" != 1 ]; then squeue -u "$USER" -o "%.10i %.45j %.8T %.10M %.10l %R"; fi
