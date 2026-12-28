#!/bin/bash
# R13: state of the jobs, then the results packed into ~/r13_results.tgz
# (records, per-batch differences and logs; the locked blocks *.pt stay here).
# From ot_depth_runs/:   bash r13_collect.sh
set -uo pipefail
cd "$(dirname "$0")"
echo "--- jobs still in the queue (empty: none)"
squeue -u "$USER" -h -o "%.10i %.45j %.8T %.10M %R" 2>/dev/null | grep r13_ || true
n_done=$(grep -l "=== R13 DONE" logs/r13_*.out 2>/dev/null | wc -l)
echo "--- logs ($n_done of $(grep -vc '^#' r13_jobs.txt) jobs done)"
for f in logs/r13_*.out; do
    [ -e "$f" ] || { echo "no log yet"; break; }
    if grep -q "=== R13 DONE" "$f"; then
        echo "done:     $f"
    else
        echo "NOT DONE: $f | last line: $(tail -n 1 "$f" | cut -c1-150)"
    fi
done
echo "--- archive"
tar -czf "$HOME/r13_results.tgz" --exclude="*.pt" runs/r13 logs/r13_*.out \
    && sha256sum "$HOME/r13_results.tgz" && ls -l "$HOME/r13_results.tgz"
