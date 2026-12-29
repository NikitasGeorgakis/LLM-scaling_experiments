#!/bin/bash
# R10 (review/r10/PLAN.md): one GPU job per line of r10_jobs.txt, all
# submitted at once. The jobs do not depend on each other or on this terminal:
# once they are in the queue you can log out.
#
# From ot_depth_runs/ on a login node that has Slurm:
#     bash r10_submit.sh
# Options (environment variables):
#     ONLY=pythia-1b_hard_ot,llama-3.2-1b_hard_ot   only these jobs (tags of r10_jobs.txt)
#     R10_SUFFIX=_b       other output directory (runs/r10/<tag>_b)
#     DRY=1               print the sbatch commands, submit nothing
#     FETCH=0             do not download a model that is missing from the cache
set -euo pipefail
cd "$(dirname "$0")"
source r8_env.sh
ONLY=${ONLY:-}
SUF=${R10_SUFFIX:-}
DRY=${DRY:-0}
FETCH=${FETCH:-1}

if [ "$DRY" != 1 ]; then
    command -v sbatch >/dev/null || { echo "no sbatch on $(hostname): use a login node that has Slurm (ssh kuma2)"; exit 2; }
fi
# Stops here, before anything is submitted, if a file, a model or a pool is
# missing. With FETCH=1 a model that the scratch clean-up removed from the
# cache is downloaded first (pinned revision); nothing is downloaded otherwise.
FETCH_ARG=""
if [ "$FETCH" = 1 ]; then FETCH_ARG=--fetch; fi
python3 r10_preflight.py $FETCH_ARG ${ONLY:+--only "$ONLY"} ${SUF:+--suffix "$SUF"}

mkdir -p logs runs/r10
n_jobs=0
while read -r TAG MODEL REV SEL SELTAG L0 ARM POS GAM MIN; do
    case "$TAG" in ''|\#*) continue ;; esac
    if [ -n "$ONLY" ] && ! echo ",$ONLY," | grep -q ",$TAG,"; then continue; fi
    cmd=(sbatch --job-name="r10_$TAG$SUF" --time="$MIN"
         r10.sbatch "$TAG$SUF" "$MODEL" "$REV" "$SEL" "$SELTAG" "$L0" "$ARM" "$POS" "$GAM")
    if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
    n_jobs=$(( n_jobs + 1 ))
done < r10_jobs.txt
echo "=== R10: $n_jobs jobs ==="
if [ "$DRY" != 1 ]; then squeue -u "$USER" -o "%.10i %.28j %.8T %.10M %.10l %R"; fi
