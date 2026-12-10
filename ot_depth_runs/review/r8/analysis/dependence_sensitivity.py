#!/usr/bin/env python3
"""Serial dependence of per-batch differences in the two out-of-sample confirmations
(R1b: GPT-2 Large copy_next@34 on pool C; R8: locked cells on FineWeb-Edu L_conf).

  python dependence_sensitivity.py <r1b final.json> <r8 oos_per_batch.npz>
"""
import json, sys
import numpy as np
from scipy import stats

def ac(d, lag=1):
    d = np.asarray(d, float) - np.mean(d)
    return float((d[:-lag] * d[lag:]).sum() / (d * d).sum())

def iid_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(d[rng.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])

def block_ci(d, B, n=10000, seed=0):
    rng = np.random.default_rng(seed); nb = len(d) // B
    bl = d[:nb * B].reshape(nb, B)
    return np.percentile(bl[rng.integers(0, nb, (n, nb))].reshape(n, -1).mean(1), [2.5, 97.5])

def report(name, d, unit):
    n = len(d); se = d.std(ddof=1) / np.sqrt(n)
    t = d.mean() + np.array([-1, 1]) * stats.t.ppf(0.975, n - 1) * se
    k = d.argmin(); dd = np.delete(d, k)
    print(f"{name}: n={n} mean={d.mean():.4e} lag-1 autocorr={ac(d):+.2f}")
    print(f"   iid bootstrap {np.round(iid_ci(d) / unit, 2)}  t {np.round(t / unit, 2)}  "
          + "  ".join(f"block({B}) {np.round(block_ci(d, B) / unit, 2)}" for B in (2, 4, 8)) + f"  (units of {unit:g} nats)")
    print(f"   negative batches {int((d < 0).sum())}/{n}; largest single batch = {d[k] / d.sum():.1%} of the total; "
          f"mean without it {dd.mean():.4e}, CI {np.round(iid_ci(dd, seed=1) / unit, 2)}")

j = json.load(open(sys.argv[1]))
report("R1b copy_next@34, pool C", np.array(j["per_candidate_losses"]["copy_next"]) - np.array(j["base_losses"]), 1e-3)
Z = np.load(sys.argv[2])
for k in Z.files:
    if k != "base":
        report("R8 " + k, Z[k], 1e-5)
