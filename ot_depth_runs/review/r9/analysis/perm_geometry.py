#!/usr/bin/env python3
"""R9, item 1: geometry of the two layers, value of the barycenter objective,
atoms, transport plans and functional differences, per cell (read-only).

usage (from ot_depth_runs/):  python3 -I review/r9/analysis/perm_geometry.py .
"""
import json, sys, os
import numpy as np

root = sys.argv[1]
ORDER = [("gpt2-large", "11"), ("gpt2-large", "16"), ("pythia-1.4b", "2"),
         ("pythia-410m", "5"), ("llama-3.2-1b", "12"), ("llama-3.2-1b", "7")]
S = {m: json.load(open(os.path.join(root, "runs/r9/perm", m, "summary.json")))
     for m in sorted({m for m, _ in ORDER})}

def cell(m, i):
    return S[m]["positions"][i]

print("=== A. Geometry of the two layers")
print(f"{'cell':22s} {'units':>6s} {'D2idx':>9s} {'D2opt':>9s} {'opt/idx':>8s} {'rematch':>8s} {'refsq':>9s} {'D2opt/2refsq':>12s} {'D2idx/2refsq':>12s} {'spread_ref':>10s}")
for m, i in ORDER:
    P = cell(m, i)
    g = P["geometry"]
    refsq = g["prod"]["mean_sq_norm"] / g["prod"]["mean_sq_norm_ratio"]
    refsp = g["prod"]["spread"] / g["prod"]["spread_ratio"]
    print(f"{m+'@'+i:22s} {P['units']:6d} {P['index_coupling_D2']:9.4f} {P['D2']:9.4f} {P['D2']/P['index_coupling_D2']:8.3f} {P['hard_rematched_frac']:8.4f} {refsq:9.4f} {P['D2']/(2*refsq):12.3f} {P['index_coupling_D2']/(2*refsq):12.3f} {refsp/refsq:10.3f}")

print("\n=== B. Exact objective (2) relative to its minimum D^2/4:  objective/(D^2/4) - 1")
vs = ("prod", "perm1", "init_x1", "init_hard", "hard")
print(f"{'cell':22s} " + " ".join(f"{v:>10s}" for v in vs) + "   W2sq_to_i / W2sq_to_next (prod)")
for m, i in ORDER:
    P = cell(m, i)
    eo = P["exact_objective"]
    print(f"{m+'@'+i:22s} " + " ".join(f"{eo[v]['rel_gap_to_D2_over_4']:+10.4f}" for v in vs)
          + f"   {eo['prod']['W2sq_to_i']:.4f} / {eo['prod']['W2sq_to_next']:.4f}  (D2/4={P['D2']/4:.4f})")

print("\n=== C. Atoms: mean squared norm and spread relative to the layers; distance from the initialisation")
vs2 = ("prod", "perm1", "perm2", "init_x1", "init_hard", "hard", "index_midpoint")
for m, i in ORDER:
    P = cell(m, i)
    g = P["geometry"]
    print(f"{m+'@'+i}")
    for v in vs2:
        r = g[v]
        print(f"    {v:15s} norm^2 ratio {r['mean_sq_norm_ratio']:.3f}  spread ratio {r['spread_ratio']:.3f}  rel dist to init {r['rel_dist_to_init'] if r['rel_dist_to_init'] is None else round(r['rel_dist_to_init'],4)}")

print("\n=== D. Last-round plans (production)")
for m, i in ORDER:
    P = cell(m, i)
    for v in ("prod", "init_x1", "init_hard"):
        d = P["plans_last_round"][v]
        a, b = d["plan_i"], d["plan_next"]
        print(f"{m+'@'+i:22s} {v:10s} plan_i: row {a['row_marginal_maxdev']:.2e} col {a['col_marginal_maxdev']:.2e} eff med {a['eff_sources_median']:.1f} [{a['eff_sources_min']:.1f},{a['eff_sources_max']:.1f}] mass {a['mass']:.6f} | plan_next: row {b['row_marginal_maxdev']:.2e} col {b['col_marginal_maxdev']:.2e} eff med {b['eff_sources_median']:.1f} [{b['eff_sources_min']:.1f},{b['eff_sources_max']:.1f}]")

print("\n=== E. W2^2 between measures of related variants, relative to mean |z|^2")
for m, i in ORDER:
    P = cell(m, i)
    print(f"{m+'@'+i:22s} " + "  ".join(f"{k} {v['rel_to_mean_sq_norm']:.3g}" for k, v in P["W2sq_between"].items()))

print("\n=== F. Update G(h)-h at gamma=1 on batch 0: relative difference, and norm relative to prod")
for m, i in ORDER:
    P = cell(m, i)
    print(f"{m+'@'+i:22s} " + "  ".join(f"{k} {v:.3g}" for k, v in P["update_rel_diff_gamma1"].items()))
    print(f"{'':22s} norms/prod: " + "  ".join(f"{k} {v:.3f}" for k, v in P["update_norm_rel_to_prod"].items()))
