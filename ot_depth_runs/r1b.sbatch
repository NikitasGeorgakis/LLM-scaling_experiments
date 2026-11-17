#!/bin/bash
#SBATCH --job-name=otd-r1b
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R1b: pre-specified loss-only secondary analysis outside J (review/r1b/PLAN.md,
# committed before this package). gpt2-large copy_next at i=34 (F35,F36),
# gamma = 0.1 fixed; ONE evaluation on pools/C_final.jsonl, 40 batches,
# 10,000 bootstrap resamples. Confirmed iff dL < -1e-3 and 95% CI upper < 0
# (read from runs/r1b_final/final.json; NOT the 'confirmed' field, see PLAN).
# Integrity check: L0 on C_final must be 2.749915 (as in R5).
# Estimated GPU time ~10 min.

set -uo pipefail   # no -e: a failed step must not hide the summary
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

if [ ! -s pools/C_final.jsonl ]; then
    echo "!!! pool pools/C_final.jsonl not found"
    exit 1
fi

python3 lock_fixed.py --device cuda --out runs/r1b_locked \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r1b_locked"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r1b_locked;"; }

python3 run_final_pool.py --model-key gpt2-large --pool pools/C_final.jsonl \
    --n-batches 40 \
    --candidates "runs/r1b_locked/*.pt" \
    --device cuda --out runs/r1b_final \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r1b_final"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r1b_final;"; }

echo "=== R1B DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
