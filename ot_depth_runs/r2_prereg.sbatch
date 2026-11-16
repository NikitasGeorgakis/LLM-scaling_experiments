#!/bin/bash
#SBATCH --job-name=otd-r2-prereg
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R2 (trajectory test, Pythia-410m checkpoints): re-screened at the 3 lowest-dL
# positions per checkpoint, full grid + refine at the top position, no confirmation.
# Estimated GPU time ~49 min; --time set to ~2.5x (min 3 h).

set -uo pipefail   # no -e: a failed run must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

# prereg410m_step512: top-3 by min mean dL over the original grid: 22 (-1.33e-04 @ 0.1), 12 (-6.23e-05 @ 0.1), 7 (+1.91e-08 @ 0.0001)
python3 run_screen.py --model-key pythia-410m --revision step512 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 22 \
    --positions 22,12,7 --device cuda --out runs/r2_prereg410m_step512 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step512"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step512;"; }

# prereg410m_step1000: top-3 by min mean dL over the original grid: 10 (-7.93e-05 @ 0.03), 9 (-6.98e-05 @ 0.1), 0 (-6.60e-05 @ 0.03)
python3 run_screen.py --model-key pythia-410m --revision step1000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 10 \
    --positions 10,9,0 --device cuda --out runs/r2_prereg410m_step1000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step1000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step1000;"; }

# prereg410m_step2000: top-3 by min mean dL over the original grid: 7 (-1.03e-03 @ 0.1), 10 (-9.04e-04 @ 0.1), 9 (-8.71e-04 @ 0.1)
python3 run_screen.py --model-key pythia-410m --revision step2000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 7 \
    --positions 7,10,9 --device cuda --out runs/r2_prereg410m_step2000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step2000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step2000;"; }

# prereg410m_step4000: top-3 by min mean dL over the original grid: 7 (-1.35e-03 @ 0.1), 9 (-1.10e-03 @ 0.1), 5 (-1.09e-03 @ 0.1)
python3 run_screen.py --model-key pythia-410m --revision step4000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 7 \
    --positions 7,9,5 --device cuda --out runs/r2_prereg410m_step4000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step4000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step4000;"; }

# prereg410m_step8000: top-3 by min mean dL over the original grid: 5 (-1.99e-03 @ 0.1), 7 (-1.20e-03 @ 0.1), 10 (-9.93e-04 @ 0.1)
python3 run_screen.py --model-key pythia-410m --revision step8000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 5 \
    --positions 5,7,10 --device cuda --out runs/r2_prereg410m_step8000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step8000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step8000;"; }

# prereg410m_step16000: top-3 by min mean dL over the original grid: 5 (-3.39e-03 @ 0.1), 6 (-1.42e-03 @ 0.1), 4 (-1.18e-03 @ 0.1)
python3 run_screen.py --model-key pythia-410m --revision step16000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 5 \
    --positions 5,6,4 --device cuda --out runs/r2_prereg410m_step16000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step16000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step16000;"; }

# prereg410m_step32000: top-3 by min mean dL over the original grid: 5 (-2.76e-03 @ 0.1), 4 (-2.58e-03 @ 0.1), 6 (-1.21e-03 @ 0.1)
python3 run_screen.py --model-key pythia-410m --revision step32000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 5 \
    --positions 5,4,6 --device cuda --out runs/r2_prereg410m_step32000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step32000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step32000;"; }

# prereg410m_step64000: top-3 by min mean dL over the original grid: 5 (-2.33e-03 @ 0.1), 4 (-1.77e-03 @ 0.1), 6 (-1.06e-03 @ 0.1)
python3 run_screen.py --model-key pythia-410m --revision step64000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 5 \
    --positions 5,4,6 --device cuda --out runs/r2_prereg410m_step64000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step64000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step64000;"; }

# prereg410m_step143000: top-3 by min mean dL over the original grid: 5 (-1.59e-03 @ 0.1), 4 (-1.12e-03 @ 0.1), 9 (-5.18e-04 @ 0.1)
python3 run_screen.py --model-key pythia-410m --revision step143000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 5 \
    --positions 5,4,9 --device cuda --out runs/r2_prereg410m_step143000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_prereg410m_step143000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_prereg410m_step143000;"; }

echo "=== R2_PREREG DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
