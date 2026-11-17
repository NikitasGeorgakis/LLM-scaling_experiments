#!/bin/bash
#SBATCH --job-name=otd-r4b-gpt2-H
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R4b: GPT-2 Large on the held-out selection pool H_sel (Pile validation split):
# barycenter at all positions (full grid, refine), and copy_next at positions
# 34 and 11 (full grid, refine at 34; the R1 cell). No confirmation.
# Estimated GPU time ~97 min; --time ~2x, rounded up.

set -uo pipefail   # no -e: a failed run must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

if [ ! -s pools_heldout/H_sel.jsonl ]; then
    echo "!!! pool pools_heldout/H_sel.jsonl not found"
    exit 1
fi

python3 run_screen.py --model-key gpt2-large --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4b_gpt2_bary_H \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4b_gpt2_bary_H"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4b_gpt2_bary_H;"; }

python3 run_screen.py --model-key gpt2-large --construction copy_next \
    --pool pools_heldout/H_sel.jsonl --grid full --positions 34,11 --refine --refine-at 34 \
    --device cuda --out runs/r4b_gpt2_copy_H \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4b_gpt2_copy_H"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4b_gpt2_copy_H;"; }

echo "=== R4B_GPT2_H DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
