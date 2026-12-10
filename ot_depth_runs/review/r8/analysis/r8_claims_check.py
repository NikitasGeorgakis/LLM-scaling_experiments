import json, sys, os
import numpy as np
R = sys.argv[1]
ARMS = ["otdus_released", "otdus_aligned", "barycenter", "naive", "copy_next"]
base = 0.75 * 60821504 / (1235814400 + 60821504)
for pool in ("fwe_sel", "pile_H"):
    neg_hi = 0; tot_hi = 0; lat_gt = 0; lat_cells = 0; lat_max = 0; allcells = 0
    for a in ARMS:
        d = "runs/r8/pile_H" if pool == "pile_H" else ("runs/r8/fwe_sel_otdus" if a.startswith("otdus") else "runs/r8/fwe_sel_ours")
        S = json.load(open(os.path.join(R, d, a, "summary.json")))
        for i in S["positions"]:
            recs = dict(S["records"][str(i)])
            rf = (S.get("refine") or {}).get(str(i))
            if rf:
                for k, v in rf["records"].items():
                    recs.setdefault(k, v)
            for k, r in recs.items():
                if r["gamma"] > 0: allcells += 1
                if r["gamma"] >= 0.1:
                    tot_hi += 1; neg_hi += r["dL_raw"] < 0
            lat = (S["records"][str(i)]["1.0"]["Ceff"] - base) / 0.25
            lat_cells += 1; lat_gt += lat > 1e-3; lat_max = max(lat_max, lat)
    print(f"{pool}: cells gamma>0: {allcells}; cells with gamma>=0.1: {tot_hi}, of which dL<0: {neg_hi}; (arm,pos) with latency term >0.1%: {lat_gt}/{lat_cells}, max {100*lat_max:.2f}%")
# position of the worst gamma=1 harm per arm; TinyLlama/Mistral numbers
print("TinyLlama best small-gamma:", -7.634973526000977e-4 / 1.9611930513381959 * 100, "%; Mistral:", -6.35671615600586e-05 / 1.6014137649536133 * 100, "%")
print("Kaplan parity Llama: alpha_N/L =", 100 * 0.076 / 16, "% ; ratio to 0.0075% =", 0.475 / 0.0075, "; to 0.011% =", 0.475 / 0.011)
O = json.load(open(os.path.join(R, "runs/r8/fwe_conf/oos.json")))
print("OOS L0", O["L0_conf"], "pool sha", O["pool_sha256"])
S = json.load(open(os.path.join(R, "runs/r8/fwe_sel_ours/copy_next/summary.json")))
print("sel pool sha", S["pool_sha256"], "L0", S["L0_sel"], "ppl", np.exp(S["L0_sel"]))
print("copy_next loss_only", {k: S["loss_only"][k] for k in ("i", "gamma", "dL_sel", "rel", "ci", "KL", "rep")})
for a, d in (("otdus_released", "runs/r8/fwe_sel_otdus"), ("otdus_aligned", "runs/r8/fwe_sel_otdus"), ("barycenter", "runs/r8/fwe_sel_ours"), ("naive", "runs/r8/fwe_sel_ours")):
    s = json.load(open(os.path.join(R, d, a, "summary.json")))["loss_only"]
    print(a, s["i"], s["gamma"], f"{1e5*s['dL_sel']:.3f} [{1e5*s['ci'][0]:.3f}, {1e5*s['ci'][1]:.3f}] src={s['source']}")
for a in ARMS:
    e = O["arms"][a]["lossonly"]
    print("OOS", a, f"{1e5*e['dL_conf']:.3f} [{1e5*e['ci'][0]:.3f}, {1e5*e['ci'][1]:.3f}] p={e['p_one_sided']:.3g} J_retains={e['J_retains_on_conf']}")
