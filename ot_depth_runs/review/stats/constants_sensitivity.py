#!/usr/bin/env python3
"""Sensitivity of the verdicts of the 56 full-grid screens (R1, R2, R3, R4, R4b; called re-run screens
in earlier versions) to the constants of J. Recomputed from the stored summary.json files; no model
evaluation. Per position: gamma_hat = argmin J over feasible gamma (ties to the smallest gamma); the gate
is retained iff J(gamma_hat) < 0 = J(0) and dL(gamma_hat) < -delta. A screen 'retains' if any of its
positions does. KL and D_rep are as run (first batch); C_eff is that of results/ceff.csv.

Usage: python3 -I constants_sensitivity.py EXTRACTS OUT.json
  EXTRACTS  directory with r1_extract/, r2_extract/, r345_extract/, r4b_extract/ (see README.md)"""
import json, glob, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results"))
from ceff import with_ceff  # noqa: E402

ROOT = sys.argv[1]
BASE = dict(lam_L=1.0, lam_KL=0.1, lam_rep=0.05, lam_eff=0.05, lam_g=0.01,
            eps_KL=0.05, eps_rep=0.05, eps_eff=0.10, eps_L=1e-8, delta=1e-3,
            bKL=1.0, brep=1.0, beff=1.0)      # b*: multipliers of the feasibility bounds only

dirs = (sorted(glob.glob(f"{ROOT}/r1_extract/runs/r1_*"))
        + [d for d in sorted(glob.glob(f"{ROOT}/r2_extract/runs/r2_*")) if "latency" not in d]
        + sorted(glob.glob(f"{ROOT}/r345_extract/runs/r3_*"))
        + sorted(glob.glob(f"{ROOT}/r345_extract/runs/r4_*"))
        + sorted(glob.glob(f"{ROOT}/r4b_extract/runs/r4b_*")))
assert len(dirs) == 56, len(dirs)

screens = []
for d in dirs:
    s = with_ceff(json.load(open(d + "/summary.json")))
    pos = {}
    for p, gs in s["records"].items():
        for g, r in gs.items():
            if float(g) > 0:
                pos.setdefault(int(p), []).append(r)
    if s.get("refine_records"):
        ri = int(s.get("refined", {}).get("i"))
        for g, r in s["refine_records"].items():
            if float(g) > 0:
                pos.setdefault(ri, []).append(r)
    screens.append(dict(name=os.path.basename(d), L0=s["L0_sel"], pos=pos, construction=s.get("construction")))

def feasible(r, c):
    return (r["dL_raw"] <= 0.0 and r["KL"] <= c["eps_KL"] * c["bKL"] and r["rep"] <= c["eps_rep"] * c["brep"]
            and r["Ceff"] <= c["eps_eff"] * c["beff"])

def J(r, L0, c):
    return (c["lam_L"] * r["dL_raw"] / (abs(L0) + c["eps_L"]) + c["lam_KL"] * r["KL"] / c["eps_KL"]
            + c["lam_rep"] * r["rep"] / c["eps_rep"] + c["lam_eff"] * r["Ceff"] / c["eps_eff"]
            + c["lam_g"] * r["gamma"] ** 2)

def retained_positions(sc, c):
    out = []
    for p, cells in sc["pos"].items():
        feas = [r for r in cells if feasible(r, c)]
        if not feas:
            continue
        best = min(feas, key=lambda r: (J(r, sc["L0"], c), r["gamma"]))
        if J(best, sc["L0"], c) < 0 and best["dL_raw"] < -c["delta"]:
            out.append((p, best["gamma"], J(best, sc["L0"], c), best["dL_raw"] / sc["L0"]))
    return out

def count(**kw):
    c = dict(BASE)
    for k, v in kw.items():
        if k.startswith("x_"):                       # multiplier of a base constant
            for name in k[2:].split("+"):
                c[name] = BASE[name] * v
        else:
            c[k] = v
    names = [sc["name"] for sc in screens if retained_positions(sc, c)]
    return len(names), names

# sanity: recorded feasibility flags equal the recomputed ones at the base constants
mism = sum(1 for sc in screens for cells in sc["pos"].values() for r in cells if bool(r["feasible"]) != feasible(r, BASE))
ncell = sum(len(cells) for sc in screens for cells in sc["pos"].values())
print(f"cells: {ncell}; feasibility mismatches at base constants: {mism}")
print("base:", count()[0], "/56")
print("\n-- efficiency weight x m (reference: price_sensitivity.py)")
for m in [0, 0.1, 0.25, 0.5, 1, 2]:
    n, names = count(x_lam_eff=m); print(f"  m={m:<5} {n:>2}/56")

res = {}
KS = [0, 0.05, 0.1, 0.125, 0.2, 0.25, 0.5, 2, 4, 10]
for label, key in [("lam_KL", "x_lam_KL"), ("lam_rep", "x_lam_rep"), ("lam_gamma", "x_lam_g"),
                   ("lam_KL, lam_rep, lam_gamma jointly", "x_lam_KL+lam_rep+lam_g"),
                   ("bounds only: KL", "x_bKL"), ("bounds only: drift", "x_brep"), ("bounds only: KL and drift", "x_bKL+brep"),
                   ("eps_KL as defined (bound and normaliser)", "x_eps_KL"), ("eps_rep as defined", "x_eps_rep"),
                   ("eps_KL and eps_rep as defined", "x_eps_KL+eps_rep"), ("eps_eff as defined", "x_eps_eff"),
                   ("delta", "x_delta")]:
    print(f"\n-- {label} x k")
    row = {}
    for k in KS:
        if k == 0 and ("eps" in key or key.startswith("x_b")):
            continue
        n, names = count(**{key: k}); row[k] = n
        print(f"  k={k:<5} {n:>2}/56  {', '.join(names[:6])}")
    res[label] = row

# thresholds: smallest joint multiplier of the three non-cost weights at which no screen retains a gate
def first_zero(key, lo=0.0, hi=1.0, steps=2000):
    ks = np.linspace(lo, hi, steps + 1)
    last_bad = None
    for k in ks:
        if count(**{key: float(k)})[0] > 0:
            last_bad = float(k)
    return last_bad
print("\n-- largest multiplier k in [0,1] at which some screen still retains a gate (None: never)")
for label, key in [("lam_KL", "x_lam_KL"), ("lam_rep", "x_lam_rep"), ("lam_gamma", "x_lam_g"),
                   ("joint", "x_lam_KL+lam_rep+lam_g")]:
    k = first_zero(key); print(f"  {label:<10} {k}")
    res["threshold " + label] = k

print("\n-- joint lenient scalings")
for f in [2, 4]:
    kw = {"x_lam_KL+lam_rep+lam_g+lam_eff": 1.0 / f, "x_bKL+brep+beff": float(f)}
    n, names = count(**kw); print(f"  all four penalty weights / {f}, all bounds x {f}: {n}/56  {', '.join(names)}")
    res[f"all weights /{f}, bounds x{f}"] = n
n, names = count(x_lam_KL=0.0, x_lam_rep=0.0, x_lam_g=0.0); print(f"  cost term only (other three weights 0, bounds kept): {n}/56  {', '.join(names)}")
n, names = count(**{"x_lam_KL+lam_rep+lam_g": 0.0, "x_bKL+brep": 1e9}); print(f"  cost term only, no KL/drift bounds: {n}/56  {', '.join(names)}")
json.dump(res, open(sys.argv[2], "w"), indent=1)
