#!/usr/bin/env python3
"""R9, item 1: the blocks that R9 shares with earlier runs give the same
per-batch losses (read-only).

usage (from ot_depth_runs/):
  python3 -I review/r9/analysis/perm_crosscheck.py . <dir with runs/r5_locked_gpt2>

The second argument is a directory into which review/r345/r345_results.tgz
has been unpacked (it holds runs/r5_locked_gpt2/diffs_*.npy).

  GPT-2 Large, position 11 (pool A):  R9 as-run block  = R5 barycenter
                                      R9 exact barycenter = R5 hard_ot
                                      R9 index-wise average = R5 naive
  Llama-3.2-1B, positions 12 and 7:   R9 index-wise average = R8 naive

Exit status 0 if every per-batch difference is exactly 0.
"""
import os
import sys

import numpy as np

root, r5root = sys.argv[1], sys.argv[2]
G = (0.1, 0.2, 0.5, 1.0)
ok = True

r9 = np.load(os.path.join(root, "runs/r9/perm/gpt2-large/diffs.npz"))
assert [float(g) for g in r9["gammas"]] == list(G)
grid5 = [0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.5, 1.0]
for r5name, r9name in (("barycenter", "prod"), ("hard_ot", "hard"), ("naive", "naive")):
    d = np.load(os.path.join(r5root, "runs/r5_locked_gpt2", f"diffs_{r5name}.npy"))
    assert d.shape == (len(grid5), 25), d.shape
    worst = max(float(np.abs(d[grid5.index(g)] - r9[f"diffs_p11_{r9name}"][k]).max()) for k, g in enumerate(G))
    ok = ok and worst == 0.0
    print(f"GPT-2 Large, position 11: R5 {r5name:10s} against R9 {r9name:5s}: largest per-batch difference {worst}")

r9l = np.load(os.path.join(root, "runs/r9/perm/llama-3.2-1b/diffs.npz"))
z = np.load(os.path.join(root, "runs/r8/fwe_sel_ours/naive/screen.npz"), allow_pickle=True)
g8 = [float(x) for x in z["gammas"]]
p8 = [int(p) for p in z["positions"]]
for p in (12, 7):
    worst = max(float(np.abs(z["diffs"][p8.index(p), g8.index(g)] - r9l[f"diffs_p{p}_naive"][k]).max())
                for k, g in enumerate(G))
    ok = ok and worst == 0.0
    print(f"Llama-3.2-1B, position {p:2d}: R8 naive      against R9 naive: largest per-batch difference {worst}")

print("\nRESULT:", "OK" if ok else "DIFFERENCES FOUND")
sys.exit(0 if ok else 1)
