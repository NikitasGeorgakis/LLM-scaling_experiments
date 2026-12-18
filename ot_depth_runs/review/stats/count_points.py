#!/usr/bin/env python3
"""Grid points (position, gamma > 0) at which the selection rule was evaluated in the extended
pipeline, and those whose loss reduction exceeds the price of the block alone.

A gate can be retained only if J(gamma) < 0. Since KL and D_rep are non-negative, this requires
    -dL / L0  >  0.5 * C_eff + 0.01 * gamma^2        (the price of the block).
The script counts, per group of screens, the grid points evaluated and those above the price, and
for the latter prints (2 KL + D_rep) / (gain - price).

Usage: python3 -I count_points.py REPO EXTRACTS
  REPO      root of the repository (contains ot_depth_runs/)
  EXTRACTS  directory with r1_extract/, r2_extract/, r345_extract/, r4b_extract/ (the unpacked
            review/*/r*_results.tgz archives)
No model is evaluated; only stored results are read."""
import glob, json, os, sys
import numpy as np

REPO, EXT = sys.argv[1], sys.argv[2]
RUNS = REPO + "/ot_depth_runs/runs"

def load(d):
    p = d + "/summary.json"
    return json.load(open(p)) if os.path.exists(p) else None

# C_eff as run, per model (smallest stored value: the most lenient price)
ceff = {}
for d in glob.glob(EXT + "/*_extract/runs/*") + glob.glob(RUNS + "/r8/*/*"):
    s = load(d)
    if not s or "records" not in s: continue
    v = [r["Ceff"] for gs in s["records"].values() for g, r in gs.items() if float(g) > 0]
    ceff[s["model"]] = min(ceff.get(s["model"], 1.0), min(v))
print("C_eff as run:", {k.split("/")[-1]: round(v, 4) for k, v in sorted(ceff.items())})

total = 0
above = []

# first screens: only the per-batch loss differences are stored
n = 0; cells = 0; worst = 0.0
for d in sorted(glob.glob(RUNS + "/*")):
    b = os.path.basename(d)
    if not b.startswith(("e2_", "e3_", "e4_", "e5_pool", "e7_", "prereg410m_step")): continue
    s = load(d); z = np.load(d + "/screen.npz", allow_pickle=False)
    g = z["gammas"]; m = z["diffs"].mean(-1); L0 = s["L0_sel"]; ce = ceff[s["model"]]
    cells += m.shape[0]
    for gi, gg in enumerate(g):
        if gg <= 0: continue
        gain = -m[:, gi] / L0; price = 0.5 * ce + 0.01 * gg * gg
        n += m.shape[0]; worst = max(worst, float((gain / price).max()))
        assert not (gain > price).any()
print("first screens: %d cells, %d grid points, 0 above the price; largest gain/price %.2f" % (cells, n, worst))
total += n

def points(s):
    """distinct (position, gamma>0) records of a full-grid screen, refinement included"""
    pts = {}
    for pos, gs in s["records"].items():
        for g, r in gs.items():
            if float(g) > 0: pts[(str(pos), round(float(g), 6))] = r
    rr = s.get("refine_records") or {}                       # R1-R4b: one refined position per screen
    rpos = str((s.get("refined") or {}).get("i"))
    for g, r in rr.items():
        if float(g) > 0: pts.setdefault((rpos, round(float(g), 6)), r)
    for pos, blk in (s.get("refine") or {}).items():          # R8: three refined positions per arm
        for g, r in blk["records"].items():
            if float(g) > 0: pts.setdefault((str(pos), round(float(g), 6)), r)
    return pts

def scan(name, dirs):
    global total
    n = 0
    for d in dirs:
        s = load(d)
        if not s or "records" not in s: continue
        L0 = s["L0_sel"]
        for (pos, g), r in points(s).items():
            n += 1
            gain = -r["dL_raw"] / L0; price = 0.5 * r["Ceff"] + 0.01 * g * g
            if gain > price:
                above.append((os.path.basename(d), pos, g, gain, price, (2 * r["KL"] + r["rep"]) / (gain - price)))
    print("%s: %d screens, %d grid points" % (name, sum(1 for d in dirs if load(d) and "records" in load(d)), n))
    total += n

full = (sorted(glob.glob(EXT + "/r1_extract/runs/r1_*"))
        + [d for d in sorted(glob.glob(EXT + "/r2_extract/runs/r2_*")) if "latency" not in d]
        + sorted(glob.glob(EXT + "/r345_extract/runs/r3_*")) + sorted(glob.glob(EXT + "/r345_extract/runs/r4_*"))
        + sorted(glob.glob(EXT + "/r4b_extract/runs/r4b_*")))
scan("full-grid screens R1-R4b", full)

# R5: one record file per construction
n = 0
for p in sorted(glob.glob(EXT + "/r345_extract/runs/r5_locked_gpt2/records_*.json")):
    s = json.load(open(p)); L0 = s["records"]["0.0"]["loss"]
    for g, r in s["records"].items():
        if float(g) <= 0: continue
        n += 1
        gain = -r["dL_raw"] / L0; price = 0.5 * r["Ceff"] + 0.01 * float(g) ** 2
        assert gain <= price
print("R5: %d grid points" % n); total += n

scan("R8", sorted(glob.glob(RUNS + "/r8/*/*")))

print("TOTAL grid points with gamma > 0: %d" % total)
print("above the price of the block: %d" % len(above))
for a in sorted(above, key=lambda x: (x[0], x[2])):
    print("   %-24s position %s gamma %-5g gain %.3f%% price %.3f%% (2KL+Drep)/(gain-price) = %.1f" % (a[0], a[1], a[2], 100 * a[3], 100 * a[4], a[5]))
