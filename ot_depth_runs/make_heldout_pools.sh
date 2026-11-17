#!/bin/bash
# R3: held-out pools from the Pile's own validation and test splits, which are
# disjoint from train (and so from every existing pool, all drawn from train).
#   H_sel  (1500 docs): monology/pile-uncopyrighted, validation (val.jsonl.zst)
#   H_conf (1500 docs): monology/pile-uncopyrighted, test       (test.jsonl.zst)
# Written to pools_heldout/ with its own manifest.json; pools/manifest.json is
# not touched. Then documents each pool's subset mix (pool_components.py).
#
# --data-files is required: datasets' automatic split inference for this repo
# only exposes "train" (from train/*.jsonl.zst); val/test files are ignored
# unless named explicitly.
#
# Run on the Kuma LOGIN node (needs network), from ot_depth_runs/:
#     bash make_heldout_pools.sh

set -euo pipefail
cd "$(dirname "$0")"
source $HOME/venvs/otbli/bin/activate
export HF_HOME=${HF_HOME:-/scratch/georgaki/hf_cache}

OUT=pools_heldout
for f in "$OUT/H_sel.jsonl" "$OUT/H_conf.jsonl"; do
    if [ -e "$f" ]; then
        echo "refusing to overwrite $f (its sha256 may already be recorded); move it away first" >&2
        exit 1
    fi
done

python3 make_pools.py --source hf:monology/pile-uncopyrighted:validation \
    --data-files val.jsonl.zst --pool H_sel=1500 --out "$OUT"

python3 make_pools.py --source hf:monology/pile-uncopyrighted:test \
    --data-files test.jsonl.zst --pool H_conf=1500 --out "$OUT"

python3 pool_components.py --manifest "$OUT/manifest.json" \
    --out "$OUT/components.json"

sha256sum "$OUT"/H_sel.jsonl "$OUT"/H_conf.jsonl
echo "=== held-out pools done ==="
