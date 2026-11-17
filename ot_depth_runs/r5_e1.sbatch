#!/bin/bash
#SBATCH --job-name=otd-r5-e1
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R5: E1 (RUNBOOK section 8) with saved output: one locked evaluation of every
# saved candidate on the untouched pool C_final. If no candidate file exists
# (none was locked in E1/E3), run_final_pool.py writes a base-only final.json
# (L0, per-batch base losses, candidate_globs, empty results) and a header-only
# final.csv.
# Estimated GPU time ~15 min; --time ~2x, rounded up.

set -uo pipefail   # no -e: a failed run must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

python3 run_final_pool.py --model-key gpt2-large --pool pools/C_final.jsonl \
    --n-batches 40 \
    --candidates "runs/locked_gpt2/*.pt" "runs/e3_copy_next/locked/*.pt" "runs/e3_hard_ot/locked/*.pt" \
    --pairwise copy_next,hard_ot,barycenter,naive \
    --device cuda --out runs/r5_e1_final \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r5_e1_final"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r5_e1_final;"; }

echo "=== R5_E1 DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
