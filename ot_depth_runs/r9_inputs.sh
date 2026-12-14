#!/bin/bash
# R9 (review/r9/PLAN.md): check that the code, pools and stored runs that R9
# reads are the versions of the paper's repository (review/r9/EXPECTED.sha256),
# then record their hashes, with R9's own files, in review/r9/INPUTS.sha256.
# Every R9 job verifies INPUTS.sha256 before it starts.
# From ot_depth_runs/ (login node):   bash r9_inputs.sh
set -uo pipefail
cd "$(dirname "$0")"
missing=0
while read -r sha path; do
    [ -e "$path" ] || { echo "MISSING $path"; missing=1; }
done < review/r9/EXPECTED.sha256
[ $missing -eq 0 ] || { echo "inputs missing; nothing written"; exit 1; }
if ! sha256sum -c --quiet review/r9/EXPECTED.sha256; then
    echo "an input differs from the repository's version; nothing written"; exit 1
fi
test -e "$HOME/otbli/otbli/config.py" || { echo "MISSING ~/otbli/otbli/config.py"; exit 1; }
sha256sum review/r9/PLAN.md r9_common.py r9_perm.py r9_r8pos6.py r9_r1b_kl.py \
    r9_pool_tokens.py r9_perm.sbatch r9_r8pos6.sbatch r9_r1b_kl.sbatch \
    $(awk '{print $2}' review/r9/EXPECTED.sha256) "$HOME/otbli/otbli/config.py" \
    > review/r9/INPUTS.sha256
echo "OK: $(wc -l < review/r9/EXPECTED.sha256) inputs match the repository;" \
     "review/r9/INPUTS.sha256 written ($(wc -l < review/r9/INPUTS.sha256) files)"
