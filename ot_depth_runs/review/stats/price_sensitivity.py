#!/usr/bin/env python3
"""Retention under J as a function of the efficiency weight, for the 56
re-run screens (R1, R2, R3, R4, R4b). The efficiency term is the same for
every gamma > 0 of a screen, so lowering it shifts all gamma > 0 cells by the
same amount and leaves the argmin cell unchanged: a screen retains a gate at
multiplier m (lambda_eff -> m * 0.05) iff J'_min + m * e < 0 and the argmin
cell is material (dL < -delta), with J' = J without the efficiency term.
Hence each screen has a break-even multiplier m* = -J'_min / e (0 if the
argmin cell is immaterial or J'_min >= 0)."""
import json, glob, os, sys
import numpy as np

ROOT = sys.argv[1]; OUT = sys.argv[2]
LAM = dict(L=1.0, KL=0.1, rep=0.05, eff=0.05, g=0.01)
EPS = dict(KL=0.05, rep=0.05, eff=0.10, L=1e-8)
DELTA = 1e-3
ALPHA_N = 0.076                      # Kaplan et al. (2020)
BLOCKS = {"gpt2-large": 36, "pythia-410m": 24, "pythia-1b": 16,
          "pythia-1.4b": 24, "pythia-2.8b": 32}


def model_key(m):
    m = m.split("/")[-1]
    return "gpt2-large" if "gpt2" in m else m


dirs = (sorted(glob.glob(f"{ROOT}/r1_extract/runs/r1_*"))
        + [d for d in sorted(glob.glob(f"{ROOT}/r2_extract/runs/r2_*")) if "latency" not in d]
        + sorted(glob.glob(f"{ROOT}/r345_extract/runs/r3_*"))
        + sorted(glob.glob(f"{ROOT}/r345_extract/runs/r4_*"))
        + sorted(glob.glob(f"{ROOT}/r4b_extract/runs/r4b_*")))
assert len(dirs) == 56, len(dirs)

rows = []
for d in dirs:
    s = json.load(open(d + "/summary.json"))
    L0 = s["L0_sel"]; mk = model_key(s["model"])
    cells = []
    for p, gs in s["records"].items():
        for g, r in gs.items():
            if float(g) > 0:
                cells.append((int(p), r))
    if s.get("refine_records"):
        ri = s.get("refined", {}).get("i")
        for g, r in s["refine_records"].items():
            if float(g) > 0:
                cells.append((ri, r))
    feas = [(p, r) for p, r in cells if r["feasible"]]
    ceffs = sorted({round(r["Ceff"], 6) for _, r in feas})
    def Jp(r):
        return (LAM["L"] * r["dL_raw"] / (abs(L0) + EPS["L"]) + LAM["KL"] * r["KL"] / EPS["KL"]
                + LAM["rep"] * r["rep"] / EPS["rep"] + LAM["g"] * r["gamma"] ** 2)
    def eff(r):
        return LAM["eff"] * r["Ceff"] / EPS["eff"]
    def retained(m):
        """Selection rule of Section 4 with lambda_eff -> m * lambda_eff."""
        best = min(feas, key=lambda pr: (Jp(pr[1]) + m * eff(pr[1]), pr[1]["gamma"]))
        r = best[1]
        return (Jp(r) + m * eff(r) < 0) and (r["dL_raw"] < -DELTA), best
    # break-even multiplier by bisection on the (monotone) retention indicator
    ok0, best0 = retained(0.0)
    if ok0:
        lo, hi = 0.0, 4.0
        assert not retained(hi)[0]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if retained(mid)[0] else (lo, mid)
        mstar = lo
    else:
        mstar = 0.0
    ok, best = retained(mstar * 0.999) if mstar > 0 else retained(0.0)
    e = eff(best[1]); jmin = Jp(best[1]); material = best[1]["dL_raw"] < -DELTA
    m_sl = (ALPHA_N / BLOCKS[mk]) / e
    rows.append(dict(screen=os.path.basename(d), model=mk, L0=L0, e=e, ceff_values=sorted(ceffs),
                     argmin_pos=best[0], argmin_gamma=best[1]["gamma"],
                     argmin_dL_rel=best[1]["dL_raw"] / L0, Jprime_min=jmin,
                     material=bool(material), m_star=mstar, m_scaling_law=m_sl,
                     retained_at_scaling_law=bool(mstar > m_sl)))

# out-of-sample R1b cell (Table r1b): copy_next@34, gamma = 0.1, pool C
r1b = dict(dL=-7.80e-3, L0=2.7499, KL=2.4e-4, rep=4.6e-4, gamma=0.1, Ceff=0.0186)
jp = (r1b["dL"] / r1b["L0"] + LAM["KL"] * r1b["KL"] / EPS["KL"] + LAM["rep"] * r1b["rep"] / EPS["rep"]
      + LAM["g"] * r1b["gamma"] ** 2)
e1b = LAM["eff"] * r1b["Ceff"] / EPS["eff"]
r1b_m = -jp / e1b

grid = np.unique(np.concatenate([[0.0], np.geomspace(0.005, 2.0, 400), [0.25, 0.5, 1.0]]))
count = [int(sum(r["m_star"] > m for r in rows)) for m in grid]
# direct check of the step function at a few multipliers (argmin recomputed per m)
out = dict(rows=rows, r1b_m_star=r1b_m, grid=grid.tolist(), retained=count,
           scaling_law_m={k: (ALPHA_N / BLOCKS[k]) / (LAM['eff'] * v / EPS['eff'])
                          for k, v in {"gpt2-large": 0.0186, "pythia-410m": 0.0226,
                                       "pythia-1b": 0.0356, "pythia-1.4b": 0.0258,
                                       "pythia-2.8b": 0.0207}.items()})
json.dump(out, open(OUT, "w"), indent=1)

for m in [1.0, 0.5, 0.25, 0.1, 0.05, 0.0]:
    print(f"m = {m:<5}: screens retaining a gate = {sum(r['m_star'] > m for r in rows)}/56")
print("R1b out-of-sample break-even multiplier: %.3f" % r1b_m)
print("scaling-law multipliers:", {k: round(v, 3) for k, v in out["scaling_law_m"].items()})
print("retained at own scaling-law rate:", [r["screen"] for r in rows if r["retained_at_scaling_law"]])
print("\nTop break-even multipliers:")
for r in sorted(rows, key=lambda r: -r["m_star"])[:16]:
    print("  %-26s %-12s m*=%.3f  argmin pos %s g=%-6s dL/L0=%+.3f%% material=%s e=%.4f" % (
        r["screen"], r["model"], r["m_star"], r["argmin_pos"], r["argmin_gamma"],
        100 * r["argmin_dL_rel"], r["material"], r["e"]))
print("screens whose argmin cell is immaterial:", sum(1 for r in rows if not r["material"]))
print("screens with more than one C_eff value:", [(r["screen"], r["ceff_values"]) for r in rows if len(r["ceff_values"]) > 1])
