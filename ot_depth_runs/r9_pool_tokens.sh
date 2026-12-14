#!/bin/bash
# R9d (review/r9/PLAN.md, item 4) on the Kuma LOGIN node: the labels step
# streams the Pile (network); the tokens step is offline.
# From ot_depth_runs/:   bash r9_pool_tokens.sh
set -euo pipefail
cd "$(dirname "$0")"
source r8_env.sh
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
test -n "${R8_REV:-}" || { echo "no pinned revision"; exit 2; }
if [ ! -e review/r9/pool_doc_subsets.json ]; then
    python3 r9_pool_tokens.py labels --out review/r9/pool_doc_subsets.json
fi
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 r9_pool_tokens.py tokens \
    --labels review/r9/pool_doc_subsets.json \
    --tokenizer "llama=$R8_MODEL@$R8_REV" --out runs/r9/pool_tokens
