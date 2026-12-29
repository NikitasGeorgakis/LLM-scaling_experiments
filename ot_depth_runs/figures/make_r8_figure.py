#!/usr/bin/env python3
"""Figure for R8 (Llama-3.2-1B): per-position loss change of the five arms on the
primary selection pool. Reads the run outputs only (summary.json per arm).

  python make_r8_figure.py <root with runs/r8/...> <out.pdf>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
ARMS = [("otdus_released", "runs/r8/fwe_sel_otdus", "otdus_released", "#2a78d6", "o"),
        ("otdus_aligned", "runs/r8/fwe_sel_otdus", "otdus_aligned", "#eb6834", "s"),
        ("barycenter", "runs/r8/fwe_sel_ours", "barycenter", "#1baf7a", "^"),
        ("naive", "runs/r8/fwe_sel_ours", "naive", "#eda100", "D"),
        ("copy_next", "runs/r8/fwe_sel_ours", "copy_next", "#e87ba4", "v")]
EPS = dict(KL=0.05, rep=0.05, Ceff=0.10)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "text.hinting": "no_hinting", "figure.dpi": 200})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.46, 2.35))
for ax in (ax1, ax2):
    ax.axvspan(6.5, 14.5, color="#f1f0ec", lw=0, zorder=0)
    ax.grid(axis="y", color="#e2e1dc", lw=0.4, zorder=1)
    ax.set_xlabel("insertion position i (new block between i+1 and i+2)")
    ax.set_xticks(range(0, 15, 2))
    ax.set_xlim(-0.6, 14.6)

for arm, d, label, col, mk in ARMS:
    S = json.load(open(os.path.join(ROOT, d, arm, "summary.json")))
    L0 = S["L0_sel"]
    pos = S["positions"]
    g1 = [100 * S["records"][str(i)]["1.0"]["dL_raw"] / L0 for i in pos]
    best = []
    for i in pos:
        cells = [r for r in S["records"][str(i)].values() if r["gamma"] > 0]
        rf = (S.get("refine") or {}).get(str(i))
        if rf:
            cells += [r for r in rf["records"].values() if r["gamma"] > 0]
        cells = [r for r in cells if r["KL"] <= EPS["KL"] and r["rep"] <= EPS["rep"]
                 and r["Ceff"] <= EPS["Ceff"]]
        best.append(1e5 * min(r["dL_raw"] for r in cells))
    kw = dict(color=col, marker=mk, ms=3.2, lw=1.0, mec="white", mew=0.4, zorder=3)
    ax1.plot(pos, g1, label=label, **kw)
    ax2.plot(pos, best, **kw)

ax1.set_yscale("log")
ax1.set_ylim(0.15, 300)
ax1.set_yticks([0.3, 1, 3, 10, 30, 100])
ax1.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
ax1.set_ylabel(r"$\Delta L/L_0$ (%), log scale")
ax1.set_title(r"(a) Llama-3.2-1B, full strength ($\gamma=1$)", loc="left", fontsize=7)
ax1.text(7.0, 210, "upper half", fontsize=6, color="#52514e", va="top")

ax2.axhline(0, color="#8a8984", lw=0.6, zorder=2)
ax2.set_ylim(-17, 2)
ax2.set_ylabel(r"$\Delta L$ ($10^{-5}$ nats)")
ax2.set_title(r"(b) largest reduction at any gate $\gamma>0$", loc="left", fontsize=7)
ax2.text(-0.3, -15.8, r"materiality margin $\delta=100\times10^{-5}$ nats (off scale)",
         fontsize=6, color="#52514e")

h, l = ax1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=6.5,
           bbox_to_anchor=(0.5, 1.02), handlelength=1.8, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.6)
fig.savefig(OUT)
fig.savefig(os.path.splitext(OUT)[0] + ".png", dpi=200)
print("wrote", OUT)
