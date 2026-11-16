#!/bin/bash
#SBATCH --job-name=otd-r2-gpt2
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R2 (GPT-2 Large): E3, E5, E7 re-screened at the 3 positions with the lowest
# mean dL of the original run (review/r2/positions.json), full grid + refine at
# the top position, no confirmation; per-batch refine diffs -> refine_diffs.npy.
# Then the latency term of C_eff for the GPT-2 candidates (measure_latency.py).
# Estimated GPU time ~88 min; --time set to ~2.5x (min 3 h).

set -uo pipefail   # no -e: a failed run must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

OK=0; FAIL=0; FAILED_RUNS=""

# e3_copy_next: top-3 by min mean dL over the original grid: 11 (-3.15e-03 @ 0.1), 0 (-2.12e-03 @ 0.1), 1 (-1.93e-03 @ 0.1)
python3 run_screen.py --model-key gpt2-large --construction copy_next \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 11 \
    --positions 11,0,1 --device cuda --out runs/r2_e3_copy_next \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e3_copy_next"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e3_copy_next;"; }

# e3_hard_ot: top-3 by min mean dL over the original grid: 34 (-2.39e-03 @ 0.1), 16 (-1.62e-03 @ 0.1), 14 (-1.57e-03 @ 0.1)
python3 run_screen.py --model-key gpt2-large --construction hard_ot \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 34 \
    --positions 34,16,14 --device cuda --out runs/r2_e3_hard_ot \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e3_hard_ot"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e3_hard_ot;"; }

# e5_poolA: top-3 by min mean dL over the original grid: 11 (-2.71e-03 @ 0.1), 16 (-2.27e-03 @ 0.1), 17 (-1.83e-03 @ 0.1)
python3 run_screen.py --model-key gpt2-large --construction barycenter \
    --pool pools/pool_A.jsonl --grid full --refine --refine-at 11 \
    --positions 11,16,17 --device cuda --out runs/r2_e5_poolA \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e5_poolA"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e5_poolA;"; }

# e5_poolD: top-3 by min mean dL over the original grid: 17 (-3.28e-03 @ 0.1), 16 (-3.17e-03 @ 0.1), 18 (-2.13e-03 @ 0.1)
python3 run_screen.py --model-key gpt2-large --construction barycenter \
    --pool pools/D_sel.jsonl --grid full --refine --refine-at 17 \
    --positions 17,16,18 --device cuda --out runs/r2_e5_poolD \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e5_poolD"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e5_poolD;"; }

# e5_poolE: top-3 by min mean dL over the original grid: 11 (-2.01e-03 @ 0.1), 17 (-1.85e-03 @ 0.1), 18 (-1.57e-03 @ 0.1)
python3 run_screen.py --model-key gpt2-large --construction barycenter \
    --pool pools/E_sel.jsonl --grid full --refine --refine-at 11 \
    --positions 11,17,18 --device cuda --out runs/r2_e5_poolE \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e5_poolE"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e5_poolE;"; }

# e7_openwebtext: top-3 by min mean dL over the original grid: 20 (-2.66e-04 @ 0.1), 21 (-2.63e-04 @ 0.1), 12 (-1.57e-04 @ 0.1)
python3 run_screen.py --model-key gpt2-large --construction barycenter \
    --pool pools/F_openwebtext.jsonl --grid full --refine --refine-at 20 \
    --positions 20,21,12 --device cuda --out runs/r2_e7_openwebtext \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e7_openwebtext"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e7_openwebtext;"; }

# e7_wikitext: top-3 by min mean dL over the original grid: 15 (-2.51e-03 @ 0.1), 16 (-2.02e-03 @ 0.1), 17 (-1.42e-03 @ 0.1)
python3 run_screen.py --model-key gpt2-large --construction barycenter \
    --pool pools/G_wikitext.jsonl --grid full --refine --refine-at 15 \
    --positions 15,16,17 --device cuda --out runs/r2_e7_wikitext \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: r2_e7_wikitext"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS r2_e7_wikitext;"; }

mkdir -p runs/r2_latency
python3 measure_latency.py --model-key gpt2-large --construction copy_next \
    --position 34 --pool pools/pool_A.jsonl --device cuda \
    --out runs/r2_latency/gpt2-large_copy_next_p34.json \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: latency gpt2-large_copy_next_p34"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS latency gpt2-large_copy_next_p34;"; }

python3 measure_latency.py --model-key gpt2-large --construction barycenter \
    --position 11 --pool pools/pool_A.jsonl --device cuda \
    --out runs/r2_latency/gpt2-large_barycenter_p11.json \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: latency gpt2-large_barycenter_p11"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS latency gpt2-large_barycenter_p11;"; }

echo "=== R2_GPT2 DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
