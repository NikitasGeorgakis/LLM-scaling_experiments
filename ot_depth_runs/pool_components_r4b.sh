#!/bin/bash
# R4b documentation: Pile-subset composition (meta.pile_set_name) of the pools.
#   1. pools/manifest.json pools C_final, D_sel, E_sel, G_pile (unshuffled train
#      stream, re-streamed and sha256-checked by pool_components.py)
#   2. pools/pool_A.jsonl (shuffled otbli stream, matched by pool_A_components.py;
#      records 0-199 and 200-349 reported separately)
# Outputs in review/r4b/. No GPU needed; run on the Kuma LOGIN node (network),
# from ot_depth_runs/:
#     bash pool_components_r4b.sh

set -uo pipefail   # no -e: the second step runs even if the first fails
cd "$(dirname "$0")"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=${HF_HOME:-/scratch/georgaki/hf_cache}
mkdir -p review/r4b

OK=0; FAIL=0; FAILED_RUNS=""

python3 pool_components.py --manifest pools/manifest.json \
    --only C_final,D_sel,E_sel,G_pile \
    --out review/r4b/components_pools_CDEG.json \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: components_pools_CDEG"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS components_pools_CDEG;"; }

CACHE=$HOME/otbli/results/pools_gpt2-large_seed1234.pt
CACHE_ARG=()
if [ -s "$CACHE" ]; then CACHE_ARG=(--cache "$CACHE"); else echo "note: $CACHE not found; token check skipped"; fi
python3 pool_A_components.py --pool pools/pool_A.jsonl ${CACHE_ARG[@]+"${CACHE_ARG[@]}"} \
    --out review/r4b/components_pool_A.json \
    && OK=$((OK + 1)) \
    || { echo "!!! FAILED: components_pool_A"; FAIL=$((FAIL + 1)); FAILED_RUNS="$FAILED_RUNS components_pool_A;"; }

echo "=== POOL COMPONENTS DONE: $OK succeeded, $FAIL failed (of $((OK + FAIL))) ==="
if [ "$FAIL" -gt 0 ]; then echo "failed:$FAILED_RUNS"; fi
