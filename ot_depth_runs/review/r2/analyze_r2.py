import csv, json, sys, os, glob, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results"))
from ceff import with_ceff  # noqa: E402
root = sys.argv[1]
lamL, lamKL, lamrep, lameff, lamg = 1.0, 0.1, 0.05, 0.05, 0.01
eKL, erep, eeff, delta = 0.05, 0.05, 0.10, 1e-3
REF = [0.0, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
def terms(r, L0):
    g = r["gamma"]
    return [lamL*r["dL_raw"]/(abs(L0)+1e-8), lamKL*r["KL"]/eKL, lamrep*r["rep"]/erep, lameff*r["Ceff"]/eeff, lamg*g*g]
def boot(d, n=10000, seed=0):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1); return np.percentile(m, [2.5, 97.5])
out = []
for d in sorted(glob.glob(os.path.join(root, "runs/r2_*"))):
    name = os.path.basename(d)
    if name == "r2_latency": continue
    s = with_ceff(json.load(open(f"{d}/summary.json"))); z = np.load(f"{d}/screen.npz", allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    L0 = s["L0_sel"]; gam = list(z["gammas"]); pos = list(z["positions"]); D = z["diffs"]
    rdiffs = np.load(f"{d}/refine_diffs.npy", allow_pickle=False) if os.path.exists(f"{d}/refine_diffs.npy") else None
    ri = s["refined"]["i"] if s.get("refined") else None
    # check refine alignment
    if rdiffs is not None:
        rr = s["refine_records"]; keys = sorted(rr, key=float)
        assert len(keys) == rdiffs.shape[0], (name, len(keys), rdiffs.shape)
        for k, row in zip(keys, rdiffs):
            if float(k) > 0: assert abs(row.mean() - rr[k]["dL_raw"]) < 1e-9, (name, k)
    for pi, p in enumerate(pos):
        recs = {float(k): v for k, v in s["records"][str(p)].items()}
        dif = {g: D[pi, gi] for gi, g in enumerate(gam)}
        if ri == p and rdiffs is not None:
            for k, row in zip(sorted(s["refine_records"], key=float), rdiffs):
                recs[float(k)] = s["refine_records"][k]; dif[float(k)] = row
        rows = []
        for g in sorted(recs):
            r = recs[g]; t = terms(r, L0); J = sum(t)
            ci = boot(dif[g]) if g > 0 else (0.0, 0.0)
            rows.append(dict(g=g, dL=r["dL_raw"], rel=r["dL_raw"]/L0, KL=r["KL"], rep=r["rep"], Ceff=r["Ceff"], feas=r["feasible"], J=J, nonloss=sum(t[1:]), lo=ci[0], hi=ci[1]))
        pos_rows = [x for x in rows if x["g"] > 0]
        feas = [x for x in pos_rows if x["feas"]]
        bestJ = min(feas, key=lambda x: x["J"]) if feas else None
        lo_all = min(pos_rows, key=lambda x: x["dL"])
        lo_feas = min(feas, key=lambda x: x["dL"]) if feas else None
        r01 = next(x for x in rows if abs(x["g"] - 0.1) < 1e-12)
        smallmax = min((x for x in pos_rows if x["g"] <= 0.1 + 1e-12), key=lambda x: x["dL"])
        # shortfall: min over feasible gamma with dL<0 of needed/observed
        sf = None
        for x in feas:
            if x["dL"] < 0:
                need = -x["nonloss"] * (abs(L0) + 1e-8); ratio = need / x["dL"]
                if sf is None or ratio < sf[0]: sf = (ratio, x["g"], x["dL"], need)
        out.append(dict(run=name, model=meta.get("model_key"), rev=meta.get("revision"), cons=meta.get("construction"), pool=os.path.basename(str(meta.get("pool"))),
                        L0=L0, pos=int(p), refined=(ri == p), minJ=bestJ["J"] if bestJ else None, gJ=bestJ["g"] if bestJ else None,
                        Ceff=pos_rows[0]["Ceff"],
                        best_all=(lo_all["g"], lo_all["dL"], lo_all["rel"], lo_all["lo"], lo_all["hi"], lo_all["feas"]),
                        best_feas=(lo_feas["g"], lo_feas["dL"], lo_feas["rel"], lo_feas["lo"], lo_feas["hi"]) if lo_feas else None,
                        small=(smallmax["g"], smallmax["dL"], smallmax["rel"], smallmax["lo"], smallmax["hi"]),
                        g01=(r01["dL"], r01["rel"], r01["lo"], r01["hi"]),
                        sf=sf, ninfeas=sum(1 for x in pos_rows if not x["feas"]),
                        rows=rows))
json.dump(out, open(sys.argv[2], "w"), indent=1, default=float)
print(f"{'run':28s} {'pos':>3} {'L0':>6} | {'minJ':>8} {'@g':>6} | {'small-grid best (g<=.1)':>27} | {'loss-only best (any g)':>36} | {'best feasible':>28} | {'shortfall':>16}")
for o in out:
    sg = o["small"]; ba = o["best_all"]; bf = o["best_feas"]; sf = o["sf"]
    print(f"{o['run']:28s} {o['pos']:>3} {o['L0']:6.3f} | {(o['minJ'] if o['minJ'] is not None else float('nan')):+8.4f} {(o['gJ'] if o['gJ'] is not None else float('nan')):6.3f} | {sg[2]*100:+6.2f}% @{sg[0]:<6g}[{sg[3]:+.4f},{sg[4]:+.4f}] | {ba[2]*100:+6.2f}% @{ba[0]:<5g}{'F' if ba[5] else 'X'} [{ba[3]:+.4f},{ba[4]:+.4f}] | "
          + (f"{bf[2]*100:+6.2f}% @{bf[0]:<5g}[{bf[3]:+.4f},{bf[4]:+.4f}]" if bf else " "*28) + " | " + (f"{sf[0]:5.1f}x @{sf[1]:<5g}" if sf else "   n/a"))

# summary table (r2_summary.csv): analyze_r2.py <dir> <out.json> <summary.csv>
if len(sys.argv) > 3:
    r = lambda x, n: "" if x is None else round(float(x), n)
    with open(sys.argv[3], "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "model", "revision", "construction", "pool", "position", "refined", "L0", "Ceff",
                    "minJ_gamma_pos", "gamma_at_minJ", "small_grid_best_rel", "small_grid_best_gamma",
                    "full_best_feasible_rel", "full_best_feasible_gamma", "full_best_feasible_ci_lo",
                    "full_best_feasible_ci_hi", "shortfall_factor", "shortfall_gamma", "n_infeasible_gammas"])
        for o in out:
            sg, bf, sf = o["small"], o["best_feas"], o["sf"]
            w.writerow([o["run"], o["model"], o["rev"], o["cons"], o["pool"], o["pos"], bool(o["refined"]),
                        r(o["L0"], 6), r(o["Ceff"], 6), r(o["minJ"], 5), o["gJ"], r(sg[2], 6), sg[0]]
                       + ([r(bf[2], 6), bf[0], r(bf[3], 6), r(bf[4], 6)] if bf else [""] * 4)
                       + ([r(sf[0], 2), sf[1]] if sf else ["", ""]) + [o["ninfeas"]])
