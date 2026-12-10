"""Cross-pool transfer of the best barycenter cell, GPT-2 Large (no GPU): select
(position, gamma) on one Pile pool, read the same cell on the other pools.
Also paired contrasts between constructions at (F12,F13) from R5."""
import json, os, sys, glob
import numpy as np
REPO, R4B, R345 = sys.argv[1], sys.argv[2], sys.argv[3]
def boot(d, n=10000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)
pools = {}
for name, path in (("A", f"{REPO}/ot_depth_runs/runs/e5_poolA"), ("D", f"{REPO}/ot_depth_runs/runs/e5_poolD"),
                   ("E", f"{REPO}/ot_depth_runs/runs/e5_poolE"), ("H", f"{R4B}/runs/r4b_gpt2_bary_H")):
    z = np.load(os.path.join(path, "screen.npz")); S = json.load(open(os.path.join(path, "summary.json")))
    pools[name] = dict(d=z["diffs"], g=list(np.round(z["gammas"], 6)), L0=S["L0_sel"], pos=list(z["positions"]))
    print(name, z["diffs"].shape, "L0", round(S["L0_sel"], 4), "gammas", pools[name]["g"])
common = [g for g in pools["A"]["g"] if g > 0 and all(g in p["g"] for p in pools.values())]
print("common gammas:", common)
print("\nselect on row pool (best mean dL over 35 positions x gamma<=0.1), evaluate same cell on column pool: dL/L0 in % [95% CI]")
for X in pools:
    PX = pools[X]
    best = None
    for pi in range(35):
        for g in common:
            m = PX["d"][pi, PX["g"].index(g)].mean()
            if best is None or m < best[0]: best = (m, pi, g)
    m, pi, g = best
    row = f"  sel {X}: pos {PX['pos'][pi]:>2}, gamma {g:<5}  in-sample {100*m/PX['L0']:+.3f}% |"
    for Y in pools:
        if Y == X: continue
        PY = pools[Y]; d = PY["d"][pi, PY["g"].index(g)]
        lo, hi = boot(d)
        row += f"  {Y}: {100*d.mean()/PY['L0']:+.3f}% [{100*lo/PY['L0']:+.3f},{100*hi/PY['L0']:+.3f}]"
    print(row)
# leave-one-pool-out: select on the mean of three pools (relative), evaluate on the fourth
print("\nselect on the mean relative dL of three pools, evaluate on the held-out pool:")
for Y in pools:
    others = [p for p in pools if p != Y]
    best = None
    for pi in range(35):
        for g in common:
            m = np.mean([pools[o]["d"][pi, pools[o]["g"].index(g)].mean() / pools[o]["L0"] for o in others])
            if best is None or m < best[0]: best = (m, pi, g)
    m, pi, g = best
    d = pools[Y]["d"][pi, pools[Y]["g"].index(g)]; lo, hi = boot(d)
    print(f"  held-out {Y}: pos {pi}, gamma {g}: selection mean {100*m:+.3f}% -> held-out {100*d.mean()/pools[Y]['L0']:+.3f}% [{100*lo/pools[Y]['L0']:+.3f},{100*hi/pools[Y]['L0']:+.3f}]  ({1e3*d.mean():+.2f}e-3 nats)")
# R5 paired contrasts
print("\nR5 paired contrasts at (F12,F13), pool A:")
d5 = os.path.join(R345, "runs", "r5_locked_gpt2")
print("  files:", sorted(os.listdir(d5))[:12])
recs = {}
for f in sorted(glob.glob(os.path.join(d5, "records_*.json"))):
    j = json.load(open(f)); name = os.path.basename(f)[8:-5]
    recs[name] = j
    print("  ", name, "keys", list(j.keys())[:8])
