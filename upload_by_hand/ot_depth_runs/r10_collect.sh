#!/bin/bash
# R10: state of the jobs, then the results packed into ~/r10_results.tgz
# (records, per-batch differences and logs; the locked blocks *.pt stay here).
# From ot_depth_runs/:   bash r10_collect.sh
set -uo pipefail
cd "$(dirname "$0")"
echo "--- jobs still in the queue (empty: none)"
squeue -u "$USER" -h -o "%.10i %.22j %.8T %.10M %R" 2>/dev/null | grep r10_ || true
echo "--- logs"
for f in logs/r10_*.out; do
    [ -e "$f" ] || { echo "no log yet"; break; }
    if grep -q "=== R10 DONE" "$f"; then
        echo "done:     $f"
    else
        echo "NOT DONE: $f | last line: $(tail -n 1 "$f" | cut -c1-150)"
    fi
done
echo "--- archive"
tar -czf "$HOME/r10_results.tgz" --exclude='*.pt' runs/r10 logs/r10_*.out \
    && sha256sum "$HOME/r10_results.tgz" && ls -l "$HOME/r10_results.tgz"
