#!/usr/bin/env python3
"""R9, item 1: LaTeX rows of the table "The barycenter as run against six
other blocks at the same cell" of the paper, from perm_facts.json.

usage:  python3 -I review/r9/analysis/make_order_table.py review/r9/analysis/outputs/perm_facts.json
"""
import json, sys
F = json.load(open(sys.argv[1]))
C = F["cells"]
K = ["gpt2-large@11", "gpt2-large@16", "pythia-1.4b@2", "pythia-410m@5", "llama-3.2-1b@12", "llama-3.2-1b@7"]

def row(label, vals):
    return f"{label} & " + " & ".join(vals) + r" \\"

def pct(x, d=0):
    return f"{100 * x:.{d}f}"

def sg(x, d=2):
    s = f"{x:+.{d}f}"
    return "$" + s.replace("-", "-") + "$"

out = []
out.append(row("Units $m$", [str(C[k]["units"]) for k in K]))
out.append(row(r"Exact matching: units re-assigned, \%", [f"{100 * C[k]['rematched']:.2f}" for k in K]))
out.append(row(r"\quad squared distance of pairs against index pairing, \%", [sg(100 * (C[k]["D2opt_over_D2idx"] - 1), 1) for k in K]))
out.append(r"\midrule")
out.append(r"\multicolumn{7}{l}{\emph{Value of~\eqref{eq:bary} above its minimum $D^2/4$, \%}} \\")
for lab, v in (("\\quad as run", "prod"), ("\\quad renumbered", "perm1"), ("\\quad started from $F_i$", "init_x1"),
               ("\\quad started from the exact barycenter", "init_hard")):
    out.append(row(lab, [f"{100 * C[k]['gap'][v]:.1f}" for k in K]))
out.append(r"\midrule")
out.append(r"\multicolumn{7}{l}{\emph{Mean squared norm of the atoms, \% of the two layers'}} \\")
for lab, v in (("\\quad as run", "prod"), ("\\quad exact barycenter", "hard")):
    out.append(row(lab, [pct(C[k]["norm_ratio"][v]) for k in K]))
out.append(r"\midrule")
out.append(r"\multicolumn{7}{l}{\emph{Renumbered against as run (two renumberings)}} \\")
out.append(row(r"\quad $W_2^2$ between atom sets, \% of mean squared norm",
               [f"{pct(C[k]['W2_between']['perm1~prod'])}, {pct(C[k]['W2_between']['perm2~prod'])}" for k in K]))
out.append(row(r"\quad difference of the update at $\gamma=1$, \%",
               [f"{pct(C[k]['update']['perm1~prod'])}, {pct(C[k]['update']['perm2~prod'])}" for k in K]))
out.append(r"\midrule")
out.append(r"\multicolumn{7}{l}{\emph{$\dL$ at $\gamma=0.1$, $10^{-3}$ nats}} \\")
for lab, v in (("\\quad as run", "prod"), ("\\quad renumbered, first", "perm1"), ("\\quad renumbered, second", "perm2"),
               ("\\quad started from $F_i$", "init_x1"), ("\\quad started from the exact barycenter", "init_hard"),
               ("\\quad exact barycenter (\\texttt{hard\\_ot})", "hard"), ("\\quad index-wise average (\\texttt{naive})", "naive")):
    out.append(row(lab, [sg(1e3 * C[k]["dL"][v]["0.1"]) for k in K]))
out.append(r"\midrule")
out.append(r"\multicolumn{7}{l}{\emph{$\dL$ at $\gamma=1$, \% of $L_0$}} \\")
for lab, v in (("\\quad as run", "prod"), ("\\quad renumbered, first", "perm1"), ("\\quad renumbered, second", "perm2"),
               ("\\quad exact barycenter (\\texttt{hard\\_ot})", "hard"), ("\\quad index-wise average (\\texttt{naive})", "naive")):
    out.append(row(lab, [sg(C[k]["dLpct"][v]["1.0"]) for k in K]))
out.append(r"\midrule")
minJ = []
for k in K:
    minJ.append(min(C[k]["J"][v][g] for v in C[k]["J"] for g in C[k]["J"][v]))
out.append(row(r"Smallest $J$ over the seven blocks and four gates", [f"$+{x:.4f}$" for x in minJ]))
out.append(row(r"\quad efficiency term of $J$ alone", [f"$+{C[k]['eff_term']:.4f}$" for k in K]))
print("\n".join(out))
print()
print("min(J - eff term) per cell:", [round(m - C[k]["eff_term"], 6) for m, k in zip(minJ, K)])
