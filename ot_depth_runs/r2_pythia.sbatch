#!/bin/bash
#SBATCH --job-name=otd-r2-pythia
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=07:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R2 (Pythia): E2 (4 sizes) and E4 (Pythia-1.4b checkpoints; step512 and
# step143000 skipped, see review/r2/positions.json) re-screened at the 3 lowest-dL
# positions, full grid + refine at the top position, no confirmation.
# Then the latency term of C_eff for the Pythia candidates (measure_latency.py).
# Estimated GPU time ~155 min; --time set to ~2.5x (min 3 h).

set -uo pipefail   # no -e: a failed run must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

# e2_pythia-1.4b: top-3 by min mean dL over the original grid: 2 (-5.37e-03 @ 0.1), 4 (-3.83e-04 @ 0.1), 9 (-2.52e-04 @ 0.1)
python3 run_screen.py --model-key pythia-1.4b --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 2 \
    --positions 2,4,9 --device cuda --out runs/r2_e2_pythia-1.4b \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e2_pythia-1.4b"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e2_pythia-1.4b;"; }

# e2_pythia-1b: top-3 by min mean dL over the original grid: 2 (-2.60e-03 @ 0.1), 6 (-2.95e-04 @ 0.03), 5 (-2.36e-04 @ 0.03)
python3 run_screen.py --model-key pythia-1b --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 2 \
    --positions 2,6,5 --device cuda --out runs/r2_e2_pythia-1b \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e2_pythia-1b"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e2_pythia-1b;"; }

# e2_pythia-2.8b: top-3 by min mean dL over the original grid: 1 (-1.35e-03 @ 0.1), 3 (-1.02e-03 @ 0.1), 2 (-8.70e-04 @ 0.1)
python3 run_screen.py --model-key pythia-2.8b --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 1 \
    --positions 1,3,2 --device cuda --out runs/r2_e2_pythia-2.8b \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e2_pythia-2.8b"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e2_pythia-2.8b;"; }

# e2_pythia-410m: top-3 by min mean dL over the original grid: 5 (-1.59e-03 @ 0.1), 4 (-1.12e-03 @ 0.1), 9 (-5.18e-04 @ 0.1)
python3 run_screen.py --model-key pythia-410m --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 5 \
    --positions 5,4,9 --device cuda --out runs/r2_e2_pythia-410m \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e2_pythia-410m"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e2_pythia-410m;"; }

# e4_step1000: top-3 by min mean dL over the original grid: 9 (-1.09e-03 @ 0.1), 8 (-3.47e-04 @ 0.1), 6 (-2.26e-04 @ 0.1)
python3 run_screen.py --model-key pythia-1.4b --revision step1000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 9 \
    --positions 9,8,6 --device cuda --out runs/r2_e4_step1000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e4_step1000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e4_step1000;"; }

# e4_step2000: top-3 by min mean dL over the original grid: 9 (-1.17e-03 @ 0.1), 4 (-9.47e-04 @ 0.1), 8 (-6.66e-04 @ 0.1)
python3 run_screen.py --model-key pythia-1.4b --revision step2000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 9 \
    --positions 9,4,8 --device cuda --out runs/r2_e4_step2000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e4_step2000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e4_step2000;"; }

# e4_step4000: top-3 by min mean dL over the original grid: 9 (-1.10e-03 @ 0.1), 4 (-9.15e-04 @ 0.1), 8 (-6.92e-04 @ 0.1)
python3 run_screen.py --model-key pythia-1.4b --revision step4000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 9 \
    --positions 9,4,8 --device cuda --out runs/r2_e4_step4000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e4_step4000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e4_step4000;"; }

# e4_step8000: top-3 by min mean dL over the original grid: 4 (-7.93e-04 @ 0.1), 9 (-7.19e-04 @ 0.1), 3 (-5.70e-04 @ 0.1)
python3 run_screen.py --model-key pythia-1.4b --revision step8000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 4 \
    --positions 4,9,3 --device cuda --out runs/r2_e4_step8000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e4_step8000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e4_step8000;"; }

# e4_step16000: top-3 by min mean dL over the original grid: 9 (-8.18e-04 @ 0.1), 4 (-7.31e-04 @ 0.1), 3 (-6.91e-04 @ 0.1)
python3 run_screen.py --model-key pythia-1.4b --revision step16000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 9 \
    --positions 9,4,3 --device cuda --out runs/r2_e4_step16000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e4_step16000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e4_step16000;"; }

# e4_step32000: top-3 by min mean dL over the original grid: 2 (-1.41e-03 @ 0.1), 9 (-7.26e-04 @ 0.1), 3 (-7.20e-04 @ 0.1)
python3 run_screen.py --model-key pythia-1.4b --revision step32000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 2 \
    --positions 2,9,3 --device cuda --out runs/r2_e4_step32000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e4_step32000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e4_step32000;"; }

# e4_step64000: top-3 by min mean dL over the original grid: 2 (-4.02e-03 @ 0.1), 9 (-6.85e-04 @ 0.1), 4 (-6.81e-04 @ 0.1)
python3 run_screen.py --model-key pythia-1.4b --revision step64000 --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 2 \
    --positions 2,9,4 --device cuda --out runs/r2_e4_step64000 \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e4_step64000"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e4_step64000;"; }

mkdir -p runs/r2_latency
python3 measure_latency.py --model-key pythia-410m --construction barycenter \
    --position 5 --pool pools/pool_A.jsonl --device cuda \
    --out runs/r2_latency/pythia-410m_barycenter_p5.json \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: latency pythia-410m_barycenter_p5"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS latency pythia-410m_barycenter_p5;"; }

python3 measure_latency.py --model-key pythia-1.4b --construction barycenter \
    --position 2 --pool pools/pool_A.jsonl --device cuda \
    --out runs/r2_latency/pythia-1.4b_barycenter_p2.json \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: latency pythia-1.4b_barycenter_p2"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS latency pythia-1.4b_barycenter_p2;"; }

echo "=== R2_PYTHIA DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
