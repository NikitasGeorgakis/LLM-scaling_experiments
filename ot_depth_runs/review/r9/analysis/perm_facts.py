#!/usr/bin/env python3
"""R9, item 1: every number that the paper cites, computed from the result
files and written to a JSON file; a summary is printed (read-only).

usage (from ot_depth_runs/):
  python3 -I review/r9/analysis/perm_facts.py . review/r9/analysis/outputs/perm_facts.json

Feasibility as in the protocol: dL <= 0, KL <= 0.05, D_rep <= 0.05,
C_eff <= 0.10. Shortfall: (KL + drift + efficiency + gamma^2 terms of J) /
(- loss term of J), for feasible gates with dL < 0. Intervals: percentile
bootstrap over the 25 batches, 10,000 resamples, seed 0 (the paired
differences from the production block are those written by r9_perm.py).
J is that of the stored records with the C_eff of results/ceff.csv.
"""
import json, sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results"))
from ceff import of  # noqa: E402

root, outp = sys.argv[1], sys.argv[2]
ORDER = [("gpt2-large", "11"), ("gpt2-large", "16"), ("pythia-1.4b", "2"),
         ("pythia-410m", "5"), ("llama-3.2-1b", "12"), ("llama-3.2-1b", "7")]
S = {m: json.load(open(os.path.join(root, "runs/r9/perm", m, "summary.json")))
     for m in sorted({m for m, _ in ORDER})}
Z = {m: np.load(os.path.join(root, "runs/r9/perm", m, "diffs.npz")) for m in S}
VAR = ("prod", "perm1", "perm2", "init_x1", "init_hard", "hard", "naive")
G = ("0.1", "0.2", "0.5", "1.0")
EPS_KL, EPS_REP, EPS_EFF = 0.05, 0.05, 0.10

def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    bm = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return [float(x) for x in np.percentile(bm, [2.5, 97.5])]

F = {"cells": {}}
allJ, feas_red, short = [], [], []
for m, i in ORDER:
    s = S[m]; P = s["positions"][i]; L0 = s["L0"]; key = f"{m}@{i}"
    ceff = of(s["model"]); eff = 0.05 * ceff / EPS_EFF
    g = P["geometry"]
    refsq = g["prod"]["mean_sq_norm"] / g["prod"]["mean_sq_norm_ratio"]
    c = {"L0": L0, "units": P["units"], "dim": P["dim"], "Ceff": ceff,
         "rematched": P["hard_rematched_frac"],
         "D2opt_over_D2idx": P["D2"] / P["index_coupling_D2"],
         "D2opt_over_sum_sq": P["D2"] / (2 * refsq),
         "D2idx_over_sum_sq": P["index_coupling_D2"] / (2 * refsq),
         "gap": {v: P["exact_objective"][v]["rel_gap_to_D2_over_4"] for v in P["exact_objective"]},
         "norm_ratio": {v: g[v]["mean_sq_norm_ratio"] for v in g},
         "rel_dist_to_init": {v: g[v]["rel_dist_to_init"] for v in g},
         "W2_between": {k: v["rel_to_mean_sq_norm"] for k, v in P["W2sq_between"].items()},
         "update": P["update_rel_diff_gamma1"],
         "update_norm": P["update_norm_rel_to_prod"],
         "repro_max_abs": max(x["max_abs_diff"] for x in P["reproduces_reference"].values()),
         "state_identical": P["prod_state_identical_to_reference"],
         "twin": P["instrumented_equals_production"],
         "plans": {v: {"row_i": P["plans_last_round"][v]["plan_i"]["row_marginal_maxdev"],
                       "row_next": P["plans_last_round"][v]["plan_next"]["row_marginal_maxdev"],
                       "col_i": P["plans_last_round"][v]["plan_i"]["col_marginal_maxdev"],
                       "col_next": P["plans_last_round"][v]["plan_next"]["col_marginal_maxdev"],
                       "eff_i": P["plans_last_round"][v]["plan_i"]["eff_sources_median"],
                       "eff_next": P["plans_last_round"][v]["plan_next"]["eff_sources_median"]}
                   for v in P["plans_last_round"]},
         "dL": {}, "dLpct": {}, "ci": {}, "J": {}, "feasible": {}, "shortfall": {},
         "vs_prod": {}}
    for v in VAR:
        c["dL"][v], c["dLpct"][v], c["ci"][v], c["J"][v], c["feasible"][v], c["shortfall"][v] = {}, {}, {}, {}, {}, {}
        for k, gm in enumerate(G):
            r = P["records"][v][gm]; J = dict(P["J"][v][gm], eff=eff)
            J["J"] = J["loss"] + J["KL"] + J["rep"] + J["eff"] + J["gamma2"]
            d = Z[m][f"diffs_p{i}_{v}"][k]
            assert abs(d.mean() - r["dL_raw"]) < 1e-15
            feas = (r["dL_raw"] <= 0 and r["KL"] <= EPS_KL and r["rep"] <= EPS_REP and ceff <= EPS_EFF)
            c["dL"][v][gm] = r["dL_raw"]; c["dLpct"][v][gm] = 100 * r["dL_raw"] / L0
            c["ci"][v][gm] = boot_ci(d)
            c["J"][v][gm] = J["J"]; c["feasible"][v][gm] = bool(feas)
            allJ.append((J["J"], key, v, gm))
            if feas and r["dL_raw"] < 0:
                pen = J["KL"] + J["rep"] + J["eff"] + J["gamma2"]
                sf = pen / (-J["loss"])
                c["shortfall"][v][gm] = sf
                short.append((sf, key, v, gm))
                feas_red.append((-100 * r["dL_raw"] / L0, key, v, gm))
        if v != "prod":
            c["vs_prod"][v] = {gm: {"mean": P["paired_vs_prod"][v][gm]["mean"],
                                     "ci": P["paired_vs_prod"][v][gm]["ci"]} for gm in G}
    c["eff_term"] = eff
    F["cells"][key] = c

F["n_J"] = len(allJ)
F["n_J_positive"] = sum(1 for x in allJ if x[0] > 0)
F["min_J"] = min(allJ)
F["max_feasible_reduction_pct"] = max(feas_red)
F["min_shortfall"] = min(short)
F["wallclock_s"] = {m: S[m]["wallclock_s"] for m in S}
F["wallclock_total_h"] = sum(S[m]["wallclock_s"] for m in S) / 3600
json.dump(F, open(outp, "w"), indent=1)

C = F["cells"]
rng = lambda xs: f"{min(xs):.4g} .. {max(xs):.4g}"
print("objective gap prod:", rng([c["gap"]["prod"] for c in C.values()]))
print("objective gap perm1 - prod (pp):", rng([100 * (c["gap"]["perm1"] - c["gap"]["prod"]) for c in C.values()]))
print("objective gap init_x1:", rng([c["gap"]["init_x1"] for c in C.values()]))
print("objective gap init_hard:", rng([c["gap"]["init_hard"] for c in C.values()]))
print("objective gap hard:", [f"{c['gap']['hard']:.2e}" for c in C.values()])
for v in ("prod", "perm1", "perm2", "init_x1", "init_hard", "hard", "index_midpoint"):
    print(f"norm ratio {v}:", rng([c["norm_ratio"][v] for c in C.values()]))
print("rel dist to init prod:", rng([c["rel_dist_to_init"]["prod"] for c in C.values()]))
print("W2 perm~prod:", rng([c["W2_between"][k] for c in C.values() for k in ("perm1~prod", "perm2~prod")]))
print("W2 init_x1_perm~init_x1 max:", max(c["W2_between"]["init_x1_perm~init_x1"] for c in C.values()))
print("W2 hard_perm~hard max:", max(c["W2_between"]["hard_perm~hard"] for c in C.values()))
for fam, keys in (("gpt2", ["gpt2-large@11", "gpt2-large@16"]), ("pythia", ["pythia-1.4b@2", "pythia-410m@5"]), ("llama", ["llama-3.2-1b@12", "llama-3.2-1b@7"])):
    print(f"update perm~prod {fam}:", rng([C[k]["update"][p] for k in keys for p in ("perm1~prod", "perm2~prod")]),
          "| perm2~perm1:", rng([C[k]["update"]["perm2~perm1"] for k in keys]),
          "| naive~prod:", rng([C[k]["update"]["naive~prod"] for k in keys]),
          "| hard~prod:", rng([C[k]["update"]["hard~prod"] for k in keys]))
print("update init_x1_perm~init_x1 max:", max(c["update"]["init_x1_perm~init_x1"] for c in C.values()),
      " hard_perm~hard max:", max(c["update"]["hard_perm~hard"] for c in C.values()))
print("rematched:", rng([c["rematched"] for c in C.values()]), " D2opt/D2idx:", rng([c["D2opt_over_D2idx"] for c in C.values()]),
      " D2opt/sum:", rng([c["D2opt_over_sum_sq"] for c in C.values()]), " D2idx/sum:", rng([c["D2idx_over_sum_sq"] for c in C.values()]))
print("repro max abs:", [c["repro_max_abs"] for c in C.values()], " state identical:", [c["state_identical"] for c in C.values()])
print("J: n", F["n_J"], "positive", F["n_J_positive"], "min", F["min_J"])
print("max feasible reduction:", F["max_feasible_reduction_pct"])
print("min shortfall:", F["min_shortfall"])
print("5 smallest shortfalls:", sorted(short)[:6])
print("wallclock total h:", F["wallclock_total_h"])
print()
print("labelling spread at gamma=0.1 (prod, perm1, perm2):")
for k, c in C.items():
    x = [c["dL"][v]["0.1"] for v in ("prod", "perm1", "perm2")]
    print(f"  {k}: range {max(x)-min(x):.2e} nats = {100*(max(x)-min(x))/c['L0']:.4f}% L0; /|prod| = {(max(x)-min(x))/abs(x[0]):.2f}")
print("labelling spread at gamma=1:")
for k, c in C.items():
    x = [c["dL"][v]["1.0"] for v in ("prod", "perm1", "perm2")]
    print(f"  {k}: {['%.3f%%' % (100*a/c['L0']) for a in x]} range {max(x)-min(x):.2e} = {100*(max(x)-min(x))/c['L0']:.3f}% L0")
n_excl = 0; biggest = (0, None)
for k, c in C.items():
    for v in ("perm1", "perm2"):
        d = c["vs_prod"][v]["0.1"]
        ex = d["ci"][0] > 0 or d["ci"][1] < 0
        n_excl += ex
        if abs(d["mean"]) > abs(biggest[0]): biggest = (d["mean"], (k, v, d["ci"]))
print("perm vs prod at 0.1: CI excludes zero in", n_excl, "of 12; largest", biggest)
for gm in G:
    n = sum(1 for c in C.values() for v in ("perm1", "perm2") if c["vs_prod"][v][gm]["ci"][0] > 0 or c["vs_prod"][v][gm]["ci"][1] < 0)
    mx = max(abs(c["vs_prod"][v][gm]["mean"]) for c in C.values() for v in ("perm1", "perm2"))
    print(f"  gamma {gm}: excl zero {n}/12; max |diff| {mx:.2e}")
print()
print("hard vs prod:")
for gm in G:
    print(f"  gamma {gm}:", "; ".join(f"{k.split('@')[0][:6]}@{k.split('@')[1]} {c['vs_prod']['hard'][gm]['mean']*1e3:+.2f} [{c['vs_prod']['hard'][gm]['ci'][0]*1e3:+.2f},{c['vs_prod']['hard'][gm]['ci'][1]*1e3:+.2f}]" for k, c in C.items()))
print("naive vs prod:")
for gm in G:
    print(f"  gamma {gm}:", "; ".join(f"{k.split('@')[0][:6]}@{k.split('@')[1]} {c['vs_prod']['naive'][gm]['mean']*1e3:+.2f} [{c['vs_prod']['naive'][gm]['ci'][0]*1e3:+.2f},{c['vs_prod']['naive'][gm]['ci'][1]*1e3:+.2f}]" for k, c in C.items()))
print()
print("own CI of dL at gamma 0.1 (1e-3 nats):")
for k, c in C.items():
    print(f"  {k}: " + "; ".join(f"{v} {c['dL'][v]['0.1']*1e3:+.2f} [{c['ci'][v]['0.1'][0]*1e3:+.2f},{c['ci'][v]['0.1'][1]*1e3:+.2f}] ({c['dLpct'][v]['0.1']:+.3f}%)" for v in VAR))
print()
print("plans (prod / perm1 / perm2): row marginal max deviation (i, next); median effective sources (i, next)")
for k, c in C.items():
    for v in ("prod", "perm1", "perm2", "init_x1", "init_hard"):
        p = c["plans"][v]
        print(f"  {k:18s} {v:9s} row {p['row_i']:.3g}, {p['row_next']:.3g}   eff {p['eff_i']:.1f}, {p['eff_next']:.1f}   col {p['col_i']:.1e}, {p['col_next']:.1e}")
