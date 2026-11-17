#!/bin/bash
#SBATCH --job-name=otd-r4-e2-small
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=05:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R4: E2 (barycenter, all positions, full grid, refine, no confirmation) for
# Pythia 410m, 1b, 1.4b (final checkpoint) on the held-out selection pool H_sel.
# Estimated GPU time ~134 min; --time ~2x, rounded up.

set -uo pipefail   # no -e: a failed run must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

if [ ! -s pools_heldout/H_sel.jsonl ]; then
    echo "!!! pool pools_heldout/H_sel.jsonl not found; build it first (bash make_heldout_pools.sh)"
    exit 1
fi

python3 run_screen.py --model-key pythia-410m --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_e2_pythia-410m \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_e2_pythia-410m"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_e2_pythia-410m;"; }

python3 run_screen.py --model-key pythia-1b --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_e2_pythia-1b \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_e2_pythia-1b"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_e2_pythia-1b;"; }

python3 run_screen.py --model-key pythia-1.4b --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_e2_pythia-1.4b \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_e2_pythia-1.4b"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_e2_pythia-1.4b;"; }

echo "=== R4_E2_SMALL DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
