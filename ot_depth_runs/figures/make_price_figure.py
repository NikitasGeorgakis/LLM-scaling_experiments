#!/usr/bin/env python3
"""Figure: screens that would retain a gate as the efficiency weight of J is
scaled by a multiplier m (pre-specified: m = 1). Reads price_sensitivity.json."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN, OUT = sys.argv[1], sys.argv[2]
d = json.load(open(IN))
rows = d["rows"]
mstars = np.array([r["m_star"] for r in rows])
n0 = int((mstars > 0).sum())                       # retained as m -> 0

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.79, 2.29))
INK, MUTED = "#222222", "#666666"

# step function: number of screens with m* > m
m = np.geomspace(0.01, 2.0, 2000)
cnt = np.array([(mstars > x).sum() for x in m])
ax.step(m, cnt, where="post", color=INK, lw=1.5, zorder=3)

# scaling-law exchange rate per model (Kaplan et al. 2020)
sl = d["scaling_law_m"]
lo, hi = min(sl.values()), max(sl.values())
ax.axvspan(lo, hi, color="#9ecae1", alpha=0.45, lw=0, zorder=1)
ax.text(np.sqrt(lo * hi), 14.8, "scaling-law\nexchange rate", ha="center", va="top",
        fontsize=6.5, color="#1f4e79")

# pre-specified weight
ax.axvline(1.0, color=MUTED, ls=":", lw=1.0, zorder=2)
ax.text(1.0 * 1.07, 14.8, "pre-specified\n($m=1$): 0 of 56", ha="left", va="top",
        fontsize=6.5, color=MUTED)

# copy_next at position 34 of GPT-2 Large on pools A, D, E
lab = {"r1_copy_next_p34_A": "A", "r1_copy_next_p34_D": "D", "r1_copy_next_p34_E": "E"}
for r in rows:
    if r["screen"] in lab:
        x = r["m_star"]; y = int((mstars >= x).sum())
        ax.plot([x], [y], "o", ms=3.2, color=INK, zorder=4)
        ax.text(x * 1.05, y + 0.25, lab[r["screen"]], fontsize=6.5, color=INK, ha="left", va="bottom")
ax.text(0.30, 6.2, "copy_next@34\n(GPT-2 L) on\npools A, D, E", fontsize=6.3, color=INK,
        ha="left", va="top")

# best barycenter screen
bb = [r for r in rows if r["screen"] == "r2_e2_pythia-1.4b"][0]
xb = bb["m_star"]; yb = int((mstars >= xb).sum())
ax.plot([xb], [yb], "o", ms=3.2, color=INK, zorder=4)
ax.annotate("best barycenter\n(Pythia-1.4b, pool A)", (xb, yb), xytext=(0.0115, 2.0), fontsize=6.3,
            color=INK, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkB=2))

# out-of-sample confirmation R1b (gamma fixed in advance)
x1b = d["r1b_m_star"]
ax.plot([x1b], [0.0], marker="*", ms=8, color=INK, zorder=5, clip_on=False)
ax.text(x1b * 0.93, 0.5, "out of sample (pool C)", fontsize=6.3, color=INK, ha="right", va="center")

# limit m -> 0
ax.text(0.0105, 14.8, f"{n0} of 56 with no\nefficiency term", fontsize=6.3, color=INK,
        ha="left", va="top")

ax.set_xscale("log")
ax.set_xlim(0.01, 2.0)
ax.set_ylim(0, 15)
ax.set_xlabel(r"multiplier $m$ of the efficiency weight $\lambda_{\mathrm{eff}}$")
ax.set_ylabel("screens retaining a gate")
ax.set_title("Retention under $J$ with a cheaper block (56 full-grid screens)", loc="left")
ax.grid(True, which="major", color="#dddddd", lw=0.5)
ax.grid(True, which="minor", axis="x", color="#eeeeee", lw=0.3)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=220)
print("wrote", OUT)
