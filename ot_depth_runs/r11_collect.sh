#!/bin/bash
# R11: state of the jobs, then the results packed into ~/r11_results.tgz
# (records, per-batch differences and logs; the locked blocks *.pt stay here).
# From ot_depth_runs/:   bash r11_collect.sh
set -uo pipefail
cd "$(dirname "$0")"
echo "--- jobs still in the queue (empty: none)"
squeue -u "$USER" -h -o "%.10i %.45j %.8T %.10M %R" 2>/dev/null | grep r11_ || true
n_done=$(grep -l "=== R11 DONE" logs/r11_*.out 2>/dev/null | wc -l)
echo "--- logs ($n_done of $(grep -vc '^#' r11_jobs.txt) jobs done)"
for f in logs/r11_*.out; do
    [ -e "$f" ] || { echo "no log yet"; break; }
    if grep -q "=== R11 DONE" "$f"; then
        echo "done:     $f"
    else
        echo "NOT DONE: $f | last line: $(tail -n 1 "$f" | cut -c1-150)"
    fi
done
echo "--- archive"
tar -czf "$HOME/r11_results.tgz" --exclude="*.pt" runs/r11 logs/r11_*.out \
    && sha256sum "$HOME/r11_results.tgz" && ls -l "$HOME/r11_results.tgz"
