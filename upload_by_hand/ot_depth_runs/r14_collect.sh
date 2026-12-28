#!/bin/bash
# R14: state of the jobs, then the results packed into ~/r14_results.tgz
# (out-of-sample results, per-batch differences and logs).
# From ot_depth_runs/:   bash r14_collect.sh
set -uo pipefail
cd "$(dirname "$0")"
echo "--- jobs still in the queue (empty: none)"
squeue -u "$USER" -h -o "%.10i %.45j %.8T %.10M %R" 2>/dev/null | grep r14_ || true
n_done=$(grep -l "=== R14 DONE" logs/r14_*.out 2>/dev/null | wc -l)
echo "--- logs ($n_done of $(grep -vc '^#' r14_jobs.txt) jobs done)"
for f in logs/r14_*.out; do
    [ -e "$f" ] || { echo "no log yet"; break; }
    if grep -q "=== R14 DONE" "$f"; then
        echo "done:     $f"
    else
        echo "NOT DONE: $f | last line: $(tail -n 1 "$f" | cut -c1-150)"
    fi
done
echo "--- archive"
tar -czf "$HOME/r14_results.tgz" --exclude="*.pt" runs/r14 logs/r14_*.out \
    && sha256sum "$HOME/r14_results.tgz" && ls -l "$HOME/r14_results.tgz"
