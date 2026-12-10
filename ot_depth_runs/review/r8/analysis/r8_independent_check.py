"""Independent recomputation of the R8 numbers from the raw per-batch arrays
and per-cell records (does not import the package's analysis code)."""
import json, sys, os, math
import numpy as np
R = sys.argv[1]
ARMS = ["otdus_released", "otdus_aligned", "barycenter", "naive", "copy_next"]
CFG = dict(lam_L=1.0, lam_KL=0.1, lam_rep=0.05, lam_eff=0.05, lam_g=0.01, eKL=0.05, erep=0.05, eeff=0.10, delta=1e-3, eL=1e-8)

def boot(d, n=10000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def J(r, L0):
    return (CFG["lam_L"]*r["dL_raw"]/(abs(L0)+CFG["eL"]) + CFG["lam_KL"]*r["KL"]/CFG["eKL"]
            + CFG["lam_rep"]*r["rep"]/CFG["erep"] + CFG["lam_eff"]*r["Ceff"]/CFG["eeff"] + CFG["lam_g"]*r["gamma"]**2)

def load(dirs):
    out = {}
    for d in dirs:
        for a in ARMS:
            p = os.path.join(R, d, a, "summary.json")
            if os.path.exists(p):
                S = json.load(open(p)); S["npz"] = np.load(os.path.join(R, d, a, "screen.npz"))
                rp = os.path.join(R, d, a, "refine.npz")
                S["rnpz"] = np.load(rp) if os.path.exists(rp) else None
                out[a] = S
    return out

pools = {"fwe_sel": load(["runs/r8/fwe_sel_otdus", "runs/r8/fwe_sel_ours"]), "pile_H": load(["runs/r8/pile_H"])}
res = {}
for pk, runs in pools.items():
    print(f"\n================ {pk} ================")
    for a in ARMS:
        S = runs[a]; L0 = S["L0_sel"]; grid = S["grid"]; pos = S["positions"]
        D = S["npz"]["diffs"]              # [pos, gamma, batch]
        assert D.shape == (15, 11, 25), D.shape
        assert abs(np.mean(S["base_sel_losses"]) - L0) < 1e-12
        # consistency: record means == npz means
        mx = 0.0
        cells = []
        for pi, i in enumerate(pos):
            for gi, g in enumerate(grid):
                r = S["records"][str(i)][f"{g}"]
                if g > 0:
                    mx = max(mx, abs(r["dL_raw"] - D[pi, gi].mean()))
                    cells.append(dict(i=i, g=g, dL=r["dL_raw"], KL=r["KL"], rep=r["rep"], Ceff=r["Ceff"], J=J(r, L0),
                                      feas=r["feasible"], d=D[pi, gi], src="screen"))
        for k, rf in (S.get("refine") or {}).items():
            for gi, g in enumerate(rf["rgrid"]):
                if g in grid or g == 0: continue
                r = rf["records"][f"{g}"]
                cells.append(dict(i=int(k), g=g, dL=r["dL_raw"], KL=r["KL"], rep=r["rep"], Ceff=r["Ceff"], J=J(r, L0),
                                  feas=r["feasible"], d=S["rnpz"][f"diffs_i{k}"][gi], src="refine"))
        cons = [c for c in cells if c["KL"] <= .05 and c["rep"] <= .05 and c["Ceff"] <= .10]
        neg = [c for c in cells if c["dL"] < 0]
        sig = [c for c in neg if boot(c["d"], 2000, 1)[1] < 0]
        ceffs = sorted(set(round(c["Ceff"], 6) for c in cells))
        jmin = min(cons, key=lambda c: c["J"])
        jneg = [c for c in cells if c["feas"] and c["J"] < 0]
        allmin = min(cells, key=lambda c: c["dL"])
        best = min(cons, key=lambda c: (c["dL"], c["g"], c["i"]))
        ci = boot(best["d"])
        # shortfall: min over constrained cells with dL<0 of breakeven/dL
        def be(c): return -(J(dict(dL_raw=0.0, KL=c["KL"], rep=c["rep"], Ceff=c["Ceff"], gamma=c["g"]), L0)) * (abs(L0)+CFG["eL"])
        sf = min((be(c)/c["dL"] for c in cons if c["dL"] < 0), default=float("nan"))
        g1 = [c for c in cells if c["g"] == 1.0 and c["src"] == "screen"]
        top = [c for c in g1 if c["i"] >= 7]
        se_small = np.median([c["d"].std(ddof=1)/5 for c in cells if c["g"] in (0.01, 0.03)])
        print(f"{a:15s} L0={L0:.6f} cells={len(cells)} (refine {sum(c['src']=='refine' for c in cells)}) |rec-npz|max={mx:.1e}")
        print(f"   Ceff range {min(ceffs):.5f}..{max(ceffs):.5f} -> cost term {0.05*min(ceffs)/0.1:.5f}..{0.05*max(ceffs)/0.1:.5f}")
        print(f"   feasible cells with J<0: {len(jneg)}; min J (constrained) {jmin['J']:+.5f} at (i={jmin['i']}, g={jmin['g']}); cells with dL<-delta: {sum(c['dL'] < -CFG['delta'] for c in cells)}")
        print(f"   cells dL<0: {len(neg)}/{len(cells)}; of which CI<0 (2k boot): {len(sig)}; most negative dL over ALL cells: {allmin['dL']:+.3e} at (i={allmin['i']}, g={allmin['g']}) KL={allmin['KL']:.1e}")
        print(f"   best constrained: (i={best['i']}, g={best['g']}, {best['src']}) dL={best['dL']:+.4e} ({100*best['dL']/L0:+.4f}%) CI10k=[{ci[0]:+.3e},{ci[1]:+.3e}] shortfall={sf:.0f}x")
        print(f"   gamma=1: mean {100*np.mean([c['dL'] for c in g1])/L0:+.2f}% top-half {100*np.mean([c['dL'] for c in top])/L0:+.2f}% min {100*min(c['dL'] for c in g1)/L0:+.2f}% (i={min(g1, key=lambda c: c['dL'])['i']}) max {100*max(c['dL'] for c in g1)/L0:+.2f}% (i={max(g1, key=lambda c: c['dL'])['i']}) medKL {np.median([c['KL'] for c in g1]):.4f} n_constrained {sum(c['KL']<=.05 and c['rep']<=.05 for c in g1)} n_CIabove0 {sum(boot(c['d'],2000,2)[0] > 0 for c in g1)}")
        print(f"   median SE of batch-mean dL at gamma in (0.01,0.03): {se_small:.2e} nats")
        res[(pk, a)] = dict(g1={c["i"]: c["dL"]/L0 for c in g1}, cells=cells, L0=L0)
    # profile per gamma: fraction of positions with dL<0, per arm
    print("  fraction of positions with dL<0 by gamma (screen grid):")
    for a in ARMS:
        S = runs[a]; D = S["npz"]["diffs"].mean(2)
        print(f"   {a:15s} " + " ".join(f"{g:g}:{int((D[:, gi] < 0).sum()):2d}" for gi, g in enumerate(S["grid"]) if g > 0))

print("\n== Spearman of gamma=1 harm profile between pools ==")
from scipy.stats import spearmanr
for a in ARMS:
    x = [res[("fwe_sel", a)]["g1"][i] for i in range(15)]; y = [res[("pile_H", a)]["g1"][i] for i in range(15)]
    print(f"   {a:15s} rho={spearmanr(x, y)[0]:+.3f}")
print("\n== gamma=1 dL/L0 (%) per position, fwe_sel ==")
print("   i:            " + " ".join(f"{i:>7d}" for i in range(15)))
for a in ARMS:
    print(f"   {a:15s} " + " ".join(f"{100*res[('fwe_sel', a)]['g1'][i]:7.2f}" for i in range(15)))
print("== gamma=1 dL/L0 (%) per position, pile_H ==")
for a in ARMS:
    print(f"   {a:15s} " + " ".join(f"{100*res[('pile_H', a)]['g1'][i]:7.2f}" for i in range(15)))

print("\n== OOS (fwe_conf) recomputed ==")
O = json.load(open(os.path.join(R, "runs/r8/fwe_conf/oos.json")))
Z = np.load(os.path.join(R, "runs/r8/fwe_conf/oos_per_batch.npz"))
L0c = O["L0_conf"]; print("L0_conf", L0c, "n", O["n_batches"], "pool sha", O["pool_sha256"][:16], "base mean", Z["base"].mean())
from scipy import stats
for a in ARMS:
    d = Z[f"{a}__lossonly"]; e = O["arms"][a]["lossonly"]
    ci = boot(d, 10000, 123); t = d.mean()/(d.std(ddof=1)/math.sqrt(len(d)))
    print(f"   {a:15s} (i={e['i']}, g={e['gamma']}) dL_sel={e['dL_sel']:+.3e} dL_conf={d.mean():+.4e} ({100*d.mean()/L0c:+.4f}%) CI=[{ci[0]:+.3e},{ci[1]:+.3e}] t={t:+.2f} p1={stats.t.cdf(t, len(d)-1):.2e} | json mean {e['dL_conf']:+.4e} KL {e['KL']:.2e} rep {e['rep']:.2e} g1 {e.get('dL_conf_g1.0')}")
for A, B in [("barycenter", "otdus_released"), ("copy_next", "otdus_released"), ("otdus_aligned", "otdus_released")]:
    d = Z[f"{A}__lossonly"] - Z[f"{B}__lossonly"]; ci = boot(d, 10000, 5)
    print(f"   {A} - {B}: {d.mean():+.3e} CI=[{ci[0]:+.3e},{ci[1]:+.3e}]")
print("\n== yardstick ==")
print("   cost term 0.05*Ceff/0.1 with Ceff = 0.75*60821504/(1235814400+60821504) =", 0.05*0.75*60821504/(1235814400+60821504)/0.1)
print("   Kaplan alpha_N/L =", 0.076/16, " m =", (0.076/16)/(0.05*0.75*60821504/(1235814400+60821504)/0.1))
