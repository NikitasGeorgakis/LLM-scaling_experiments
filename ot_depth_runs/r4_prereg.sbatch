#!/bin/bash
#SBATCH --job-name=otd-r4-prereg
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=09:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R4: as R3, on the held-out selection pool H_sel (Pile validation split,
# pools_heldout/, built by make_heldout_pools.sh). No confirmation; H_conf
# (Pile test split) is reserved for a confirmation if a candidate is retained.
# Estimated GPU time ~250 min; --time ~2x, rounded up.

set -uo pipefail   # no -e: a failed run must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

if [ ! -s pools_heldout/H_sel.jsonl ]; then
    echo "!!! pool pools_heldout/H_sel.jsonl not found; build it first (bash make_heldout_pools.sh)"
    exit 1
fi

python3 run_screen.py --model-key pythia-410m --revision step512 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step512 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step512"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step512;"; }

python3 run_screen.py --model-key pythia-410m --revision step1000 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step1000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step1000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step1000;"; }

python3 run_screen.py --model-key pythia-410m --revision step2000 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step2000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step2000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step2000;"; }

python3 run_screen.py --model-key pythia-410m --revision step4000 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step4000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step4000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step4000;"; }

python3 run_screen.py --model-key pythia-410m --revision step8000 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step8000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step8000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step8000;"; }

python3 run_screen.py --model-key pythia-410m --revision step16000 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step16000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step16000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step16000;"; }

python3 run_screen.py --model-key pythia-410m --revision step32000 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step32000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step32000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step32000;"; }

python3 run_screen.py --model-key pythia-410m --revision step64000 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step64000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step64000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step64000;"; }

python3 run_screen.py --model-key pythia-410m --revision step143000 --construction barycenter \
    --pool pools_heldout/H_sel.jsonl --grid full --positions all --refine \
    --device cuda --out runs/r4_prereg410m_step143000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r4_prereg410m_step143000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r4_prereg410m_step143000;"; }

echo "=== R4_PREREG DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
