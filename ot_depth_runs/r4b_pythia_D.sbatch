#!/bin/bash
#SBATCH --job-name=otd-r4b-pythia-D
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R4b: E2 (barycenter, all positions, full grid, refine, no confirmation) for
# Pythia-1.4b and Pythia-410m (final checkpoint) on selection pool D_sel.
# Estimated GPU time ~102 min; --time ~2x, rounded up.

set -uo pipefail   # no -e: a failed run must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

if [ ! -s pools/D_sel.jsonl ]; then
    echo "!!! pool pools/D_sel.jsonl not found"
    exit 1
fi

python3 run_screen.py --model-key pythia-1.4b --construction barycenter \
    --pool pools/D_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4b_e2_pythia-1.4b_D \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4b_e2_pythia-1.4b_D"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4b_e2_pythia-1.4b_D;"; }

python3 run_screen.py --model-key pythia-410m --construction barycenter \
    --pool pools/D_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4b_e2_pythia-410m_D \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4b_e2_pythia-410m_D"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4b_e2_pythia-410m_D;"; }

echo "=== R4B_PYTHIA_D DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
