#!/usr/bin/env python3
"""R9, item 1: integrity of the run (read-only).

usage (from ot_depth_runs/):  python3 -I review/r9/analysis/perm_integrity.py .

1. review/r9/INPUTS.sha256, written on the cluster by r9_inputs.sh before the
   jobs and verified by every job, lists the 30 inputs of
   review/r9/EXPECTED.sha256 with the same hashes, and the R9 plan and code
   with the hashes of the files at tag v2.2, the code of the runs (read with
   git, so the repository must be a clone with its tags).
2. For each model under runs/r9/perm/: arguments, software versions and
   timestamps; the rebuilt production block reproduces the stored screen
   batch by batch at every common gate; its instrumented twin is identical;
   for Llama-3.2-1B its state hash is the one R8 stored; diffs.npz agrees
   with the records of summary.json.

Exit status 0 if every check holds.
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

root = sys.argv[1]
ok = True


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha_at_tag(p, tag="v2.2"):
    r = subprocess.run(["git", "-C", root, "show", f"{tag}:ot_depth_runs/{p}"], capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None


def check(desc, cond):
    global ok
    ok = ok and bool(cond)
    print(f"  [{'ok' if cond else 'FAIL'}] {desc}")


def read_sums(path):
    out = {}
    for line in open(path):
        h, p = line.split(None, 1)
        out[p.strip().lstrip("*")] = h
    return out


print("== review/r9/INPUTS.sha256")
inp = read_sums(os.path.join(root, "review/r9/INPUTS.sha256"))
exp = read_sums(os.path.join(root, "review/r9/EXPECTED.sha256"))
print(f"  {len(inp)} files listed; {len(exp)} expected inputs")
check("the 30 expected inputs are listed with the expected hashes",
      len(exp) == 30 and all(inp.get(p) == h for p, h in exp.items()))
others = [p for p in inp if p not in exp]
for p in others:
    q = os.path.join(root, p)
    if os.path.isabs(p):
        # the gate constants, recorded with their path on the cluster; in the repository: ../otbli/otbli/config.py
        tail = "otbli/otbli/config.py"
        q = os.path.join(root, "..", tail)
        if p.endswith(tail) and os.path.exists(q):
            check(f"{tail} (recorded as {p}) as committed", sha(q) == inp[p])
        else:
            print(f"  outside the repository directory, recorded only: {p} {inp[p][:16]}")
    else:
        check(f"{p} as at tag v2.2", sha_at_tag(p) == inp[p])

for m in sorted(os.listdir(os.path.join(root, "runs/r9/perm"))):
    d = os.path.join(root, "runs/r9/perm", m)
    s = json.load(open(os.path.join(d, "summary.json")))
    z = np.load(os.path.join(d, "diffs.npz"))
    a = s["args"]
    print(f"\n== {m}")
    print(f"  model {s['model']} revision {a['revision']}; positions {a['positions']}; pool {a['pool']};"
          f" gates {a['gammas']}; renumbering seeds {a['perm_seeds']}")
    print(f"  barycenter: tau {a['tau']}, eta {a['bary_eta']}, rounds {a['bary_rounds']},"
          f" Sinkhorn iterations {a['bary_iters']}, cost normalisation {a['cost_norm']}; {a['dtype']}")
    e = s["env"]
    print(f"  torch {e['torch']}, transformers {e['transformers']}, numpy {e['numpy']}, scipy {e['scipy']},"
          f" POT {e['ot']}; {e.get('gpu')}; node {e['host']}")
    print(f"  started {s['started_utc']}, finished {s.get('finished_utc')}, {s.get('wallclock_s', 0):.0f} s")
    check("pool hash as expected", exp.get(a["pool"]) == s["pool_sha256"])
    check("stored screen used for the check has the expected hash", exp.get(a["ref_npz"]) == s["reference"]["sha256"])
    check("base loss equals the stored screen's", s["reference"]["L0"] == s["L0"])
    for i, P in s["positions"].items():
        rr = P["reproduces_reference"]
        worst = max(x["max_abs_diff"] for x in rr.values())
        check(f"position {i}: production block reproduces the stored screen at gates {sorted(rr)}"
              f" (largest per-batch difference {worst})", len(rr) == len(s["gammas"]) and worst == 0.0)
        check(f"position {i}: instrumented twin identical to the production block", P["instrumented_equals_production"])
        if P["prod_state_identical_to_reference"] is not None:
            check(f"position {i}: state hash equals the one stored by R8", P["prod_state_identical_to_reference"])
        w = 0.0
        for v, rec in P["records"].items():
            dd = z[f"diffs_p{i}_{v}"]
            for k, g in enumerate(s["gammas"]):
                w = max(w, abs(float(dd[k].mean()) - rec[f"{g}"]["dL_raw"]))
        check(f"position {i}: diffs.npz agrees with the records (largest difference of means {w})", w < 1e-15)

print("\nRESULT:", "OK" if ok else "CHECK THE FAILED ITEMS")
sys.exit(0 if ok else 1)
