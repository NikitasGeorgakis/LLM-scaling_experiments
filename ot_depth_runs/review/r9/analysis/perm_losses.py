#!/usr/bin/env python3
"""R9, item 1: loss change, KL, drift and J of each of the seven blocks at
each gate, with the paired difference from the production block (read-only).

usage (from ot_depth_runs/):  python3 -I review/r9/analysis/perm_losses.py .

Names of the blocks: prod (as run), perm1/perm2 (units of block i+1
renumbered), init_x1 (started from the units of block i), init_hard (started
from the exact barycenter), hard (exact barycenter, hard_ot), naive.
J is that of the stored records with the C_eff of results/ceff.csv.
"""
import json, sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results"))
from ceff import of  # noqa: E402

root = sys.argv[1]
ORDER = [("gpt2-large", "11"), ("gpt2-large", "16"), ("pythia-1.4b", "2"),
         ("pythia-410m", "5"), ("llama-3.2-1b", "12"), ("llama-3.2-1b", "7")]
S = {m: json.load(open(os.path.join(root, "runs/r9/perm", m, "summary.json")))
     for m in sorted({m for m, _ in ORDER})}
VAR = ("prod", "perm1", "perm2", "init_x1", "init_hard", "hard", "naive")
CEFF = {m: of(S[m]["model"]) for m in S}
EFF = {m: 0.05 * CEFF[m] / 0.10 for m in S}


def J_of(m, i, v, g):
    J = dict(S[m]["positions"][i]["J"][v][g], eff=EFF[m])
    J["J"] = J["loss"] + J["KL"] + J["rep"] + J["eff"] + J["gamma2"]
    return J


for m, i in ORDER:
    s = S[m]; P = s["positions"][i]; L0 = s["L0"]
    print(f"\n================ {m} position {i}   L0 = {L0:.4f}   C_eff = {CEFF[m]:.5f}")
    for g in ("0.1", "0.2", "0.5", "1.0"):
        print(f"  gamma = {g}")
        for v in VAR:
            r = P["records"][v][g]; J = J_of(m, i, v, g)
            line = (f"    {v:10s} dL {r['dL_raw']:+.3e} ({100*r['dL_raw']/L0:+.3f}% L0)  KL {r['KL']:.3e}  rep {r['rep']:.3e}"
                    f"  J {J['J']:+.4f} [loss {J['loss']:+.4f} KL {J['KL']:+.4f} rep {J['rep']:+.4f} eff {J['eff']:+.4f}]")
            if v != "prod":
                p = P["paired_vs_prod"][v][g]
                line += f"  | vs prod {p['mean']:+.2e} CI [{p['ci'][0]:+.2e}, {p['ci'][1]:+.2e}] t {p['t']:+.2f}"
            print(line)

print("\n\n=== min J over all variants and gates, per cell")
for m, i in ORDER:
    P = S[m]["positions"][i]
    best = min(((J_of(m, i, v, g)["J"], v, g) for v in VAR for g in P["J"][v]), key=lambda x: x[0])
    print(f"  {m}@{i}: min J = {best[0]:+.4f} at {best[1]}, gamma {best[2]};  eff term alone = {EFF[m]:+.4f}")

print("\n=== spread of dL across the three labellings (prod, perm1, perm2)")
for m, i in ORDER:
    s = S[m]; P = s["positions"][i]; L0 = s["L0"]
    for g in ("0.1", "0.2", "0.5", "1.0"):
        x = [P["records"][v][g]["dL_raw"] for v in ("prod", "perm1", "perm2")]
        print(f"  {m}@{i} g={g}: prod {x[0]:+.3e} perm1 {x[1]:+.3e} perm2 {x[2]:+.3e}  range {max(x)-min(x):.2e} = {100*(max(x)-min(x))/L0:.3f}% L0;  |range/prod| = {abs((max(x)-min(x))/x[0]):.2f}")
