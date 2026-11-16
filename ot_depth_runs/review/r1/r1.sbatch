#!/bin/bash
#SBATCH --job-name=otd-r1
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# R1: copy_next at GPT-2 Large position 34 (copy of F36 between F35 and F36),
# full grid + refinement, with per-gamma records (KL, rep) saved in summary.json.
# (a) pool A with a disjoint confirmation on pool B; (b), (c) pools D and E.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /scratch/georgaki/otbli-venv/bin/activate
export HF_HOME=/scratch/georgaki/hf_cache

python3 run_screen.py --model-key gpt2-large --construction copy_next \
    --positions 34 --grid full --refine --refine-at 34 \
    --pool pools/pool_A.jsonl --confirm-pool pools/pool_B.jsonl \
    --device cuda --out runs/r1_copy_next_p34_A

python3 run_screen.py --model-key gpt2-large --construction copy_next \
    --positions 34 --grid full --refine --refine-at 34 \
    --pool pools/D_sel.jsonl \
    --device cuda --out runs/r1_copy_next_p34_D

python3 run_screen.py --model-key gpt2-large --construction copy_next \
    --positions 34 --grid full --refine --refine-at 34 \
    --pool pools/E_sel.jsonl \
    --device cuda --out runs/r1_copy_next_p34_E

echo "=== R1 DONE ==="
