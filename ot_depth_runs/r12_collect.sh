#!/bin/bash
# R12: state of the jobs, then the results packed into ~/r12_results.tgz
# (records, per-batch differences and logs; the locked blocks *.pt stay here).
# From ot_depth_runs/:   bash r12_collect.sh
set -uo pipefail
cd "$(dirname "$0")"
echo "--- jobs still in the queue (empty: none)"
squeue -u "$USER" -h -o "%.10i %.45j %.8T %.10M %R" 2>/dev/null | grep r12_ || true
n_done=$(grep -l "=== R12 DONE" logs/r12_*.out 2>/dev/null | wc -l)
echo "--- logs ($n_done of $(grep -vc '^#' r12_jobs.txt) jobs done)"
for f in logs/r12_*.out; do
    [ -e "$f" ] || { echo "no log yet"; break; }
    if grep -q "=== R12 DONE" "$f"; then
        echo "done:     $f"
    else
        echo "NOT DONE: $f | last line: $(tail -n 1 "$f" | cut -c1-150)"
    fi
done
echo "--- archive"
tar -czf "$HOME/r12_results.tgz" --exclude="*.pt" runs/r12 logs/r12_*.out \
    && sha256sum "$HOME/r12_results.tgz" && ls -l "$HOME/r12_results.tgz"
