#!/bin/bash
#SBATCH --job-name=latency_extra
#SBATCH --partition=h100
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out

# Latency of one inserted block, timed against the base model, for the three
# models of the extended pipeline that R2 did not time: Pythia-1b, Pythia-2.8b,
# Llama-3.2-1B (Gap 3; review/latency_extra/README.md). Same script and settings
# as R2 (measure_latency.py: 5 batches of 8x1024 tokens, 5 warm-up and 10 timed
# rounds, float32, medians). The latency depends on the size of the block, not
# on its weights, so copy_next is used (no optimal-transport computation).
# Expected GPU time ~10 min. Run from ot_depth_runs/ after prefetch_latency.py.

set -uo pipefail   # no -e: a failed model must not stop the following ones
cd "$SLURM_SUBMIT_DIR"
source r8_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes never contact the Hub
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
sha256sum -c review/latency_extra/INPUTS.sha256 \
    || { echo "!!! inputs differ from the repository; stopping"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
date -u +"start %Y-%m-%dT%H:%M:%SZ"
mkdir -p runs/latency_extra

OK=0; FAIL=0; FAILED_RUNS=""
run() {
    local name=$1; shift
    python3 measure_latency.py "$@" --device cuda \
        --out "runs/latency_extra/${name}.json" \
        && OK=$((OK + 1)) \
        || { echo "!!! FAILED: ${name}"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS $name;"; }
}

# Pythia-1b and Pythia-2.8b: position of the top R2 cell (review/r2/positions.json), pool A as in R2
run pythia-1b_copy_next_p2   --model-key pythia-1b   --construction copy_next --position 2 --pool pools/pool_A.jsonl
run pythia-2.8b_copy_next_p1 --model-key pythia-2.8b --construction copy_next --position 1 --pool pools/pool_A.jsonl
# Llama-3.2-1B: revision and selection pool of R8 (review/r8/r8_manifest.json); copy_next at 7, its first refined position in R8
run llama-3.2-1b_copy_next_p7 --model-key meta-llama/Llama-3.2-1B \
    --revision 4e20de362430cd3b72f300e6b0f18e50e7166e08 \
    --construction copy_next --position 7 --pool pools_r8/L_sel.jsonl

date -u +"end %Y-%m-%dT%H:%M:%SZ"
echo "=== LATENCY_EXTRA DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
