#!/usr/bin/env python3
"""Paper figures from R1-R4b (CPU only, reads only saved run output).

Inputs (relative to ot_depth_runs/):
  review/r1/runs/                      R1 (copy_next@34 on A, D, E)
  review/r2/r2_results.tgz             R2 (top-3 positions, full grid, refine)
  review/r345/r345_results.tgz         R3 (trajectory, pool A), R4 (pool H), R5
  review/r4b_r1b/r4b_r1b_results.tgz   R4b (GPT-2 on H, Pythia on D)
  runs/                                original E2-E7 screens (small grid)
The archives are unpacked into a temporary directory and deleted afterwards.

Outputs:
  PDF  -> --pdf-dir   (default ../../paper/figs)
  PNG  -> --png-dir   (default ../../fig_previews, 150 dpi)
  CSV  -> --data-dir  (default figures/data)
  report (markdown) -> --report (default ../../figs_report.md)

Conventions:
  * dL is the paired per-batch loss difference (inserted - base); shown as
    100 * dL / L0 (percent of the base selection loss L0_sel).
  * CIs: 95 % percentile bootstrap of the batch mean, 10,000 resamples,
    seed 0; one resample-index matrix is drawn once and shared by all cells.
  * Refinement gammas use refine_diffs.npy where it exists (R2, R4b copy_next);
    R1's refinement gammas are shown as record means without a CI (Fig. 1a).
  * Hollow marker = the point violates a constraint (KL > 0.05, rep > 0.05 or
    C_eff > 0.1), from the per-gamma records; dL > 0 alone is not marked.
    The original runs/ have no per-gamma records. They predate commit 78f1fba
    (the dL <= 0 feasibility term), so their saved `feasible` flag is exactly
    this constraint check.
  * J = dL/|L0| + 0.1 KL/0.05 + 0.05 rep/0.05 + 0.05 C_eff/0.1 + 0.01 gamma^2,
    from the per-gamma records in summary.json and the C_eff of results/ceff.csv.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import tarfile
import tempfile

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import kendalltau, spearmanr  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
from ceff import CEFF, with_ceff  # noqa: E402

N_BOOT = 10_000
SEED = 0
FULL_W = 6.5  # in

# J constants (lam / eps), as given for the paper
LAM_KL, EPS_KL = 0.1, 0.05
LAM_REP, EPS_REP = 0.05, 0.05
LAM_EFF, EPS_EFF = 0.05, 0.1
LAM_G = 0.01
# feasibility bounds of otdepth.eval_candidate (EPS_KL, EPS_REP, EPS_EFF)
MAX_KL, MAX_REP, MAX_EFF = 0.05, 0.05, 0.10
R1B_CEFF = CEFF["gpt2-large"]

POOL_COLOR = {"A": "#2a78d6", "D": "#eb6834", "E": "#1baf7a", "H": "#6250d6",
              "C": "#4d4d4d", "OWT": "#7a7a7a", "Wiki": "#a8a8a8"}
POOL_MARKER = {"A": "o", "D": "s", "E": "^", "H": "D", "C": "*", "OWT": "v", "Wiki": "P"}
POOL_LS = {"A": "-", "D": "--", "E": "-.", "H": ":", "C": "-", "OWT": (0, (5, 1, 1, 1)),
           "Wiki": (0, (1, 2))}
POOL_ORDER = ["A", "D", "E", "H", "C", "OWT", "Wiki"]
VIOLATES = "violates KL/drift constraint"
TEXT = "#222222"
MUTED = "#666666"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT, "text.color": TEXT, "axes.grid": True,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.1, "lines.markersize": 3.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

_IDX = None


def boot(d):
    """d: [..., n_batches] -> (mean, lo, hi) over the last axis."""
    global _IDX
    d = np.asarray(d, dtype=np.float64)
    nb = d.shape[-1]
    if _IDX is None or _IDX.shape[1] != nb:
        _IDX = np.random.default_rng(SEED).integers(0, nb, size=(N_BOOT, nb))
    means = d[..., _IDX].mean(axis=-1)  # [..., N_BOOT]
    return (d.mean(axis=-1), np.percentile(means, 2.5, axis=-1),
            np.percentile(means, 97.5, axis=-1))


# ----------------------------------------------------------------- loading
def pool_label(path):
    b = os.path.basename(path or "")
    for pat, lab in [("pool_A", "A"), ("D_sel", "D"), ("E_sel", "E"),
                     ("H_sel", "H"), ("openwebtext", "OWT"), ("wikitext", "Wiki")]:
        if pat in b:
            return lab
    return b


def model_label(m):
    m = m.split("/")[-1]
    return {"gpt2-large": "GPT-2 L"}.get(m, m.replace("pythia", "Pythia"))


class Run:
    def __init__(self, phase, path):
        self.phase = phase
        self.path = path
        self.name = os.path.basename(path.rstrip("/\\"))
        self.s = with_ceff(json.load(open(os.path.join(path, "summary.json"))))
        z = np.load(os.path.join(path, "screen.npz"), allow_pickle=True)
        self.diffs = z["diffs"]
        self.gammas = z["gammas"].astype(float)
        self.positions = [int(p) for p in z["positions"]]
        recs = self.s.get("records")
        if recs:  # constraint check from the records (dL is not part of it)
            self.ok = np.array([[constraints_ok(recs[str(p)][f"{g}"]) for g in self.gammas]
                                for p in self.positions])
        else:  # pre-78f1fba runs: the saved flag is the constraint check only
            self.ok = z["feasible"].astype(bool)
        self.L0 = float(self.s["L0_sel"])
        self.pool = pool_label(self.s.get("pool"))
        self.model = model_label(self.s["model"])
        self.construction = self.s["construction"]
        self.revision = self.s.get("revision")
        m = re.search(r"step(\d+)", self.revision or "")
        self.step = int(m.group(1)) if m else 143000 if "pythia" in self.s["model"].lower() else None
        rp = os.path.join(path, "refine_diffs.npy")
        self.refine_diffs = np.load(rp) if os.path.exists(rp) else None
        self.refine_i = (self.s.get("refined") or {}).get("i")
        if self.refine_diffs is not None:
            keys = list(self.s["refine_records"])
            assert self.refine_diffs.shape[0] == len(keys), self.name
            self.refine_gammas = np.array([float(k) for k in keys])
            self.refine_ok = np.array([constraints_ok(self.s["refine_records"][k]) for k in keys])
            # consistency: refine_diffs means equal the recorded dL_raw
            rec = np.array([self.s["refine_records"][k]["dL_raw"] for k in keys])
            assert np.allclose(self.refine_diffs.mean(1), rec, atol=1e-9), self.name

    @property
    def label(self):
        return f"{self.phase}:{self.name}"

    def pidx(self, pos):
        return self.positions.index(int(pos))

    def profile(self, pos, use_refine=True):
        """gamma>0 profile at a position: gammas, per-batch diffs, constraints ok, source."""
        k = self.pidx(pos)
        sel = self.gammas > 0
        g = list(self.gammas[sel])
        D = list(self.diffs[k][sel])
        F = list(self.ok[k][sel])
        src = ["grid"] * len(g)
        if use_refine and self.refine_diffs is not None and self.refine_i == int(pos):
            for gg, dd, ff in zip(self.refine_gammas, self.refine_diffs, self.refine_ok):
                if gg <= 0:
                    continue
                hit = np.where(np.isclose(g, gg))[0]
                if len(hit):
                    assert np.allclose(D[hit[0]], dd, atol=1e-9), (self.name, gg)
                    continue
                g.append(gg); D.append(dd); F.append(bool(ff)); src.append("refine")
        o = np.argsort(g)
        return (np.array(g)[o], np.array(D)[o], np.array(F)[o], np.array(src)[o])

    def refine_means(self, pos):
        """Refinement gammas without per-batch data (R1): gamma, mean dL, constraints ok."""
        if (self.refine_diffs is not None or self.refine_i != int(pos)
                or not self.s.get("refine_records")):
            return np.array([]), np.array([]), np.array([], bool)
        grid = set(np.round(self.gammas, 12))
        rr = sorted((r for r in self.s["refine_records"].values()
                     if r["gamma"] > 0 and round(r["gamma"], 12) not in grid),
                    key=lambda r: r["gamma"])
        return (np.array([r["gamma"] for r in rr]), np.array([r["dL_raw"] for r in rr]),
                np.array([constraints_ok(r) for r in rr], bool))

    def all_records(self):
        """(position, record) over the screen and refine records."""
        out = []
        for pos, recs in self.s["records"].items():
            for r in recs.values():
                out.append((int(pos), r, "grid"))
        if self.s.get("refine_records") and self.refine_i is not None:
            have = {(p, round(r["gamma"], 12)) for p, r, _ in out}
            for r in self.s["refine_records"].values():
                if (int(self.refine_i), round(r["gamma"], 12)) not in have:
                    out.append((int(self.refine_i), r, "refine"))
        return out


def constraints_ok(r):
    return r["KL"] <= MAX_KL and r["rep"] <= MAX_REP and r["Ceff"] <= MAX_EFF


def nonloss_terms(r):
    return {"KL": LAM_KL * r["KL"] / EPS_KL, "rep": LAM_REP * r["rep"] / EPS_REP,
            "C_eff": LAM_EFF * r["Ceff"] / EPS_EFF, "gamma2": LAM_G * r["gamma"] ** 2}


def J_of(r, L0):
    return r["dL_raw"] / abs(L0) + sum(nonloss_terms(r).values())


def load_runs(root, tmp, r2_tgz):
    runs = {}

    def add(phase, d):
        if os.path.exists(os.path.join(d, "screen.npz")):
            r = Run(phase, d)
            runs[(phase, r.name)] = r

    for d in sorted(glob.glob(os.path.join(root, "review/r1/runs/*"))):
        add("R1", d)
    for tag, tgz in [("r2", r2_tgz),
                     ("r345", os.path.join(root, "review/r345/r345_results.tgz")),
                     ("r4b", os.path.join(root, "review/r4b_r1b/r4b_r1b_results.tgz"))]:
        dest = os.path.join(tmp, tag)
        os.makedirs(dest)
        with tarfile.open(tgz) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:  # Python < 3.12 without the filter argument
                tf.extractall(dest)
        for d in sorted(glob.glob(os.path.join(dest, "runs/*"))):
            n = os.path.basename(d)
            m = re.match(r"r(2|3|4|4b)_", n)
            if m:
                add(f"R{m.group(1)}", d)
    for d in sorted(glob.glob(os.path.join(root, "runs/*"))):
        add("orig", d)
    return runs


def r5_J_check(tmp):
    """Max |J(ours) - J(saved by build_locked_gpt2.py)| over R5 records."""
    worst = 0.0
    n = 0
    for f in glob.glob(os.path.join(tmp, "r345/runs/r5_locked_gpt2/records_*.json")):
        d = json.load(open(f))
        L0 = d["records"]["0.0"]["loss"]
        for r in d["records"].values():
            worst = max(worst, abs(J_of(r, L0) - r["J"]))
            n += 1
    return worst, n


# ----------------------------------------------------------------- helpers
def write_csv(path, rows, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.8g}" if isinstance(v, (float, np.floating)) else v for v in r])


def save(fig, name, a):
    os.makedirs(a.pdf_dir, exist_ok=True)
    os.makedirs(a.png_dir, exist_ok=True)
    fig.savefig(os.path.join(a.pdf_dir, name + ".pdf"))
    fig.savefig(os.path.join(a.png_dir, name + ".png"), dpi=150)
    plt.close(fig)


def pct(x, L0):
    return 100.0 * np.asarray(x) / L0


def plot_series(ax, x, m, lo, hi, feas, pool, label, ls=None):
    c = POOL_COLOR[pool]
    ax.fill_between(x, lo, hi, color=c, alpha=0.16, linewidth=0)
    ax.plot(x, m, color=c, ls=ls or POOL_LS[pool], label=None)
    mk = POOL_MARKER[pool]
    ax.plot(x[feas], m[feas], ls="none", marker=mk, color=c, mec=c)
    ax.plot(x[~feas], m[~feas], ls="none", marker=mk, mfc="white", mec=c)
    return Line2D([], [], color=c, ls=ls or POOL_LS[pool], marker=mk, label=label)


def panel_title(ax, t):
    ax.set_title(t, loc="left", fontsize=8.5, color=TEXT)


def violates_handle():
    return Line2D([], [], ls="none", marker="o", mfc="white", mec=MUTED, label=VIOLATES)


# ----------------------------------------------------------------- fig 1
def fig_gamma_profiles(runs, a, rep):
    R = lambda ph, n: runs[(ph, n)]  # noqa: E731
    panels = [
        ("(a) GPT-2 L, copy_next @ 34", 34,
         [("A", R("R1", "r1_copy_next_p34_A"), None),
          ("D", R("R1", "r1_copy_next_p34_D"), None),
          ("E", R("R1", "r1_copy_next_p34_E"), None)]),
        ("(b) GPT-2 L, barycenter @ 11", 11,
         [("A", R("R2", "r2_e5_poolA"), None),
          # R2 did not re-screen position 11 on D (its top 3 were 17, 16, 18);
          # the only D data at 11 are the original E5 screen (gamma <= 0.1).
          ("D", R("orig", "e5_poolD"), "D (γ ≤ 0.1)"),
          ("E", R("R2", "r2_e5_poolE"), None),
          ("H", R("R4b", "r4b_gpt2_bary_H"), None)]),
        ("(c) Pythia-1.4b, barycenter @ 2", 2,
         [("A", R("R2", "r2_e2_pythia-1.4b"), None),
          ("D", R("R4b", "r4b_e2_pythia-1.4b_D"), None),
          ("H", R("R4", "r4_e2_pythia-1.4b"), None)]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.35), sharey=False)
    rows = []
    rep.append("## Fig. 1 `gamma_profiles` (ΔL(γ)/L0, %)\n")
    rep.append("| panel | pool | run | min ΔL/L0 (%) [95 % CI] at γ | min over γ within constraints "
               "| ΔL/L0 at γ=1 (%) | γ violating a constraint |")
    rep.append("|---|---|---|---|---|---|---|")
    for ax, (title, pos, series) in zip(axes, panels):
        handles = []
        any_viol = False
        for pool, run, lab in series:
            g, D, F, src = run.profile(pos)
            m, lo, hi = boot(D)
            m, lo, hi = pct(m, run.L0), pct(lo, run.L0), pct(hi, run.L0)
            nb = np.full(len(g), D.shape[1])
            gr, mr, okr = run.refine_means(pos)
            if len(gr):
                # R1: refinement gammas as record means (no band), smaller markers,
                # joined into the same line as the screen grid.
                c, mk = POOL_COLOR[pool], POOL_MARKER[pool]
                mr = pct(mr, run.L0)
                ax.fill_between(g, lo, hi, color=c, alpha=0.16, linewidth=0)
                g_all = np.concatenate([g, gr])
                o = np.argsort(g_all)
                g = g_all[o]
                m = np.concatenate([m, mr])[o]
                lo = np.concatenate([lo, np.full(len(gr), np.nan)])[o]
                hi = np.concatenate([hi, np.full(len(gr), np.nan)])[o]
                F = np.concatenate([F, okr])[o]
                src = np.concatenate([src, np.full(len(gr), "refine (mean only)")])[o]
                nb = np.concatenate([nb, np.zeros(len(gr), int)])[o]
                ax.plot(g, m, color=c, ls=POOL_LS[pool])
                for msk, ms in [(nb > 0, None), (nb == 0, 2.3)]:
                    kw = {} if ms is None else {"ms": ms}
                    ax.plot(g[msk & F], m[msk & F], ls="none", marker=mk, color=c, **kw)
                    ax.plot(g[msk & ~F], m[msk & ~F], ls="none", marker=mk, mfc="white", mec=c, **kw)
                handles.append(Line2D([], [], color=c, ls=POOL_LS[pool], marker=mk, label=lab or pool))
            else:
                handles.append(plot_series(ax, g, m, lo, hi, F, pool, lab or pool))
            any_viol |= bool((~F).any())
            for i in range(len(g)):
                rows.append([title[:3], pool, run.label, pos, g[i], src[i], bool(F[i]),
                             m[i], "" if np.isnan(lo[i]) else lo[i], "" if np.isnan(hi[i]) else hi[i],
                             run.L0, int(nb[i]) or ""])

            def ci(j):
                return "(no CI)" if np.isnan(lo[j]) else f"[{lo[j]:+.4f}, {hi[j]:+.4f}]"
            k = int(np.argmin(m))
            g1 = np.where(np.isclose(g, 1.0))[0]
            mf = np.where(F, m, np.inf)
            kf = int(np.argmin(mf))
            ok_txt = f"{m[kf]:+.4f} {ci(kf)} at γ={g[kf]:g}" if np.isfinite(mf[kf]) else "none"
            rep.append(f"| {title[:3]} | {pool} | {run.label} | {m[k]:+.4f} {ci(k)} "
                       f"at γ={g[k]:g} | {ok_txt} | {(f'{m[g1[0]]:+.4f}' if len(g1) else 'n/a')} | "
                       f"{', '.join(f'{x:g}' for x in g[~F]) or 'none'} |")
        ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(8e-5, 1.25)
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
        ax.set_xlabel("gate γ")
        panel_title(ax, title)
        if any_viol:  # only when the panel has a hollow point
            handles.append(violates_handle())
        ax.legend(handles=handles, loc="lower left" if pos == 34 else "upper left", handlelength=2.2)
    axes[0].set_ylabel("ΔL / L0 (%)")
    fig.tight_layout(w_pad=1.0)
    save(fig, "gamma_profiles", a)
    write_csv(os.path.join(a.data_dir, "gamma_profiles.csv"), rows,
              ["panel", "pool", "run", "position", "gamma", "source", "constraints_ok",
               "dL_pct_L0", "ci_lo_pct", "ci_hi_pct", "L0_sel", "n_batches"])
    rep.append("\nHollow = violates KL > 0.05, rep > 0.05 or C_eff > 0.1 (ΔL > 0 is not marked). "
               "Panel (a): R1 has no refine_diffs.npy; its refinement gammas "
               "(0.05, 0.075, 0.15, 0.3, 0.4, 0.75) are record means (smaller markers, no band). "
               "Panel (b), pool D: R2 did not screen position 11 on D, so the "
               "curve is the original E5 screen (`runs/e5_poolD`, γ ≤ 0.1).\n")


# ----------------------------------------------------------------- fig 2
def fig_J_decomposition(runs, a, rep):
    run = runs[("R1", "r1_copy_next_p34_A")]
    recs = sorted([r for p, r, _ in run.all_records() if p == 34 and r["gamma"] > 0],
                  key=lambda r: r["gamma"])
    g = np.array([r["gamma"] for r in recs])
    F = np.array([constraints_ok(r) for r in recs])
    terms = {"loss  ΔL/|L0|": np.array([r["dL_raw"] / abs(run.L0) for r in recs])}
    nl = [nonloss_terms(r) for r in recs]
    terms["KL  0.1·KL/0.05"] = np.array([t["KL"] for t in nl])
    terms["rep  0.05·rep/0.05"] = np.array([t["rep"] for t in nl])
    terms["C_eff  0.05·C_eff/0.1"] = np.array([t["C_eff"] for t in nl])
    terms["γ²  0.01·γ²"] = np.array([t["gamma2"] for t in nl])
    J = np.array([J_of(r, run.L0) for r in recs])
    styles = [("#8c564b", "-", "v"), ("#c49a00", "--", "s"), ("#17a2b8", "-.", "^"),
              ("#888888", (0, (4, 1.5)), "x"), ("#d4639a", ":", "+")]
    fig, ax = plt.subplots(figsize=(FULL_W * 0.6, 2.5))
    for (lab, y), (c, ls, mk) in zip(terms.items(), styles):
        ax.plot(g, y, color=c, ls=ls, marker=mk, ms=3.2, label=lab)
    ax.plot(g, J, color="black", lw=2.0, label="J (sum)")
    ax.plot(g[F], J[F], "o", color="black", ms=3.6)
    ax.plot(g[~F], J[~F], "o", mfc="white", mec="black", ms=3.6)
    ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(8e-5, 1.25)
    ax.set_xlabel("gate γ")
    ax.set_ylabel("contribution to J")
    panel_title(ax, "GPT-2 L, copy_next @ 34, pool A")
    h, l = ax.get_legend_handles_labels()
    if (~F).any():
        h.append(Line2D([], [], ls="none", marker="o", mfc="white", mec="black", label=VIOLATES))
    ax.legend(handles=h, loc="upper left", ncol=1)
    fig.tight_layout()
    save(fig, "J_decomposition", a)
    rows = [[g[i], bool(F[i])] + [terms[k][i] for k in terms] + [J[i]] for i in range(len(g))]
    write_csv(os.path.join(a.data_dir, "J_decomposition.csv"), rows,
              ["gamma", "constraints_ok", "loss_term", "KL_term", "rep_term", "Ceff_term",
               "gamma2_term", "J"])
    jf = np.where(F, J, np.inf)
    k = int(np.argmin(jf))
    kl = int(np.argmin(terms["loss  ΔL/|L0|"]))
    rep.append("## Fig. 2 `J_decomposition` (R1, copy_next@34, A; screen + refine records)\n")
    rep.append(f"- L0 = {run.L0:.6f}; {len(g)} γ > 0 ({int((~F).sum())} violating a constraint: "
               f"{', '.join(f'{x:g}' for x in g[~F]) or 'none'}).")
    rep.append(f"- Lowest loss term: {terms['loss  ΔL/|L0|'][kl]:+.5f} at γ={g[kl]:g}; "
               f"J there = {J[kl]:+.5f} (C_eff term {terms['C_eff  0.05·C_eff/0.1'][kl]:.5f}, "
               f"KL {terms['KL  0.1·KL/0.05'][kl]:.5f}, rep {terms['rep  0.05·rep/0.05'][kl]:.5f}).")
    rep.append(f"- Minimum J over γ > 0 within constraints: {J[k]:+.5f} at γ={g[k]:g} "
               f"(J(0) = 0, so γ* = 0 {'holds' if J[k] > 0 else 'does NOT hold'}).")
    rep.append(f"- J > 0 at every γ > 0: {bool((J > 0).all())}. C_eff term range "
               f"{terms['C_eff  0.05·C_eff/0.1'].min():.5f}–{terms['C_eff  0.05·C_eff/0.1'].max():.5f}.\n")


# ----------------------------------------------------------------- fig 3
def shortfall_of(run, positions=None):
    best = None
    for pos, r, src in run.all_records():
        if positions is not None and pos not in positions:
            continue
        # feasible (constraints met) and a loss reduction; equals the code's `feasible` with dL < 0
        if r["gamma"] <= 0 or not constraints_ok(r) or r["dL_raw"] >= 0:
            continue
        assert r["feasible"], (run.label, pos, r["gamma"])
        nl = sum(nonloss_terms(r).values())
        be = -nl * abs(run.L0)
        ratio = be / r["dL_raw"]
        if best is None or ratio < best[0]:
            best = (ratio, pos, r["gamma"], r["dL_raw"], be, src)
    return best


def construction_group(r):
    """copy_next is split by the positions screened: @34 (R1, R4b) vs @11,0,1 (R2)."""
    if r.construction != "copy_next":
        return r.construction
    if 34 in r.positions:
        return "copy_next @34"
    return "copy_next @" + ",".join(str(p) for p in r.positions)


def r1b_point(tmp):
    """R1b: copy_next@34, gamma = 0.1 fixed in advance, evaluated once on C_final."""
    f = json.load(open(os.path.join(tmp, "r4b/runs/r1b_final/final.json")))
    (res,) = f["results"]
    g, L0 = res["gamma"], f["L0"]
    nl = LAM_KL * res["KL"] / EPS_KL + LAM_REP * res["rep"] / EPS_REP \
        + LAM_EFF * R1B_CEFF / EPS_EFF + LAM_G * g ** 2
    be = -nl * abs(L0)
    return {"ratio": be / res["dL"], "pos": res["i"], "gamma": g, "dL": res["dL"], "be": be,
            "L0": L0, "n_batches": f["n_batches"], "candidate": res["candidate"]}


def fig_shortfall(runs, a, rep, r1b):
    sel = [r for (ph, _), r in runs.items() if ph in ("R1", "R2", "R3", "R4", "R4b")]
    MODEL_ORDER = ["GPT-2 L", "Pythia-410m", "Pythia-1b", "Pythia-1.4b", "Pythia-2.8b"]
    groups = {}
    for r in sel:
        groups.setdefault((r.model, construction_group(r), r.pool), []).append(r)
    r1b_key = ("GPT-2 L", "copy_next @34", "C")
    groups[r1b_key] = []
    cons_order = ["copy_next @34"] + sorted(k[1] for k in groups if k[1].startswith("copy_next @1")) \
        + ["hard_ot", "barycenter"]
    keys = sorted(groups, key=lambda k: (MODEL_ORDER.index(k[0]), cons_order.index(k[1]),
                                         POOL_ORDER.index(k[2])))
    # x positions with a gap between model/construction blocks
    GAP = 0.6
    xs, x = [], 0.0
    for i, k in enumerate(keys):
        if i and keys[i - 1][:2] != k[:2]:
            x += GAP
        elif i and {keys[i - 1][2], k[2]} & {"OWT", "Wiki"}:
            x += 0.35  # room for the longer tick labels
        xs.append(x)
        x += 1
    fig, ax = plt.subplots(figsize=(FULL_W, 2.8))
    rows, missing = [], []
    summary = []
    for xi, key in zip(xs, keys):
        if key == r1b_key:
            c = POOL_COLOR["C"]
            ax.plot(xi, r1b["ratio"], ls="none", marker="*", ms=7.5, color=c, mec=c)
            rows.append(["R1b:r1b_final", "R1b", *key, None, r1b["ratio"], r1b["pos"], r1b["gamma"],
                         r1b["dL"], r1b["be"], f"final.json (C_eff = {R1B_CEFF:.4f})", r1b["L0"]])
            summary.append((key, r1b["ratio"], "R1b:r1b_final", 1, 1))
            continue
        rs = sorted(groups[key], key=lambda r: (r.step or 0, r.phase, r.name))
        vals = []
        n = len(rs)
        for j, r in enumerate(rs):
            b = shortfall_of(r, positions={34} if key[1] == "copy_next @34" else None)
            final = r.step in (None, 143000)
            if b is None:
                missing.append(r.label)
                rows.append([r.label, r.phase, *key, r.step, "", "", "", "", "", "", r.L0])
                continue
            xj = xi + (0 if n == 1 else (j - (n - 1) / 2) * min(0.6 / (n - 1), 0.09))
            c = POOL_COLOR[key[2]]
            ax.plot(xj, b[0], ls="none", marker=POOL_MARKER[key[2]], color=c,
                    ms=4.2 if final else 2.8, alpha=1.0 if final else 0.55, mec=c)
            vals.append((b[0], r))
            rows.append([r.label, r.phase, *key, r.step, b[0], b[1], b[2], b[3], b[4], b[5], r.L0])
        if vals:
            v, r = min(vals, key=lambda t: t[0])
            summary.append((key, v, r.label, len(vals), len(rs)))
    ax.set_yscale("log")
    ax.axhline(1, color="black", lw=0.8, zorder=1)
    ax.text(xs[-1] + 0.55, 1.08, "break-even (1×)", ha="right", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(xs)
    ax.set_xticklabels([k[2] for k in keys])
    ax.tick_params(axis="x", labelsize=6.6, pad=2)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylabel("break-even ΔL / observed ΔL")
    ax.grid(axis="x", visible=False)

    # label rows under the pool ticks:
    #   row 1: copy_next positions (@34, @11,0,1); Pythia model names
    #   row 2: GPT-2 L construction (copy_next spans both position groups)
    #   row 3: "GPT-2 L"
    def spans(keyfn):
        out = []
        for xi, k in zip(xs, keys):
            if out and out[-1][0] == keyfn(k):
                out[-1][2] = xi
            else:
                out.append([keyfn(k), xi, xi])
        return out

    trans = ax.get_xaxis_transform()

    def label(x0, x1, y, text, rule=False):
        ax.text((x0 + x1) / 2, y, text, transform=trans, ha="center", va="top", fontsize=6.8, color=TEXT)
        if rule:
            ax.plot([x0 - 0.3, x1 + 0.3], [y + 0.015, y + 0.015], transform=trans,
                    color="#999999", lw=0.6, clip_on=False)

    for (mc, x0, x1) in spans(lambda k: k[:2]):
        if x0 > 0:
            ax.axvline(x0 - 0.5 - GAP / 2, color="#cfcfcf", lw=0.6, zorder=0)
        if mc[0] != "GPT-2 L":
            label(x0, x1, -0.115, mc[0])
        elif "@" in mc[1]:
            label(x0, x1, -0.115, "@" + mc[1].split("@")[1])
    for (c, x0, x1) in spans(lambda k: (k[0], k[1].split(" @")[0])):
        if c[0] == "GPT-2 L":
            label(x0, x1, -0.215, c[1], rule=c[1] == "copy_next")
    gx = [x for x, k in zip(xs, keys) if k[0] == "GPT-2 L"]
    label(gx[0], gx[-1], -0.315, "GPT-2 L", rule=True)
    pools_used = [p for p in POOL_ORDER if p != "C" and any(k[2] == p for k in keys)]
    h = [Line2D([], [], ls="none", marker=POOL_MARKER[p], color=POOL_COLOR[p], label=p) for p in pools_used]
    h += [Line2D([], [], ls="none", marker="*", ms=7, color=POOL_COLOR["C"], label="C (γ fixed in advance)"),
          Line2D([], [], ls="none", marker="o", color=MUTED, ms=4.2, label="final checkpoint"),
          Line2D([], [], ls="none", marker="o", color=MUTED, ms=2.8, alpha=0.55, label="intermediate checkpoint")]
    ax.legend(handles=h, loc="lower left", ncol=5, bbox_to_anchor=(0, 1.0),
              columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout()
    save(fig, "shortfall", a)
    write_csv(os.path.join(a.data_dir, "shortfall.csv"), rows,
              ["run", "phase", "model", "construction", "pool", "step", "ratio_min",
               "position", "gamma", "dL_raw", "breakeven_dL", "source", "L0_sel"])
    rep.append("## Fig. 3 `shortfall` (min over positions and feasible γ with ΔL<0 of break-even/observed)\n")
    rep.append(f"- Runs: {len(sel)} (R1 {sum(r.phase=='R1' for r in sel)}, R2 {sum(r.phase=='R2' for r in sel)}, "
               f"R3 {sum(r.phase=='R3' for r in sel)}, R4 {sum(r.phase=='R4' for r in sel)}, "
               f"R4b {sum(r.phase=='R4b' for r in sel)}); plotted {len(sel) - len(missing)}.")
    rep.append(f"- Runs with no feasible γ > 0 with ΔL < 0 (not plotted): {', '.join(missing) or 'none'}.")
    rep.append("- copy_next is split into `@34` (R1 A/D/E; R4b H restricted to position 34, where its "
               "minimum lies) and the R2 run's positions. Not counted in the run totals: the R1b point "
               f"(pool C_final, {r1b['n_batches']} batches, γ = {r1b['gamma']:g} fixed in advance, "
               f"ΔL = {r1b['dL']:+.6f}, L0 = {r1b['L0']:.6f}, C_eff = {R1B_CEFF:.4f}): "
               f"break-even ΔL = {r1b['be']:+.6f}, ratio = {r1b['ratio']:.3f}×.")
    allv = [float(x[6]) for x in rows if x[6] != "" and x[1] != "R1b"]
    rep.append(f"- Overall minimum ratio: {min(allv):.3f}×; runs below 1× (would clear J): "
               f"{sum(v < 1 for v in allv)}.\n")
    rep.append("| model | construction | pool | min ratio | run | plotted/runs |")
    rep.append("|---|---|---|---|---|---|")
    for key, v, lab, nv, nr in summary:
        rep.append(f"| {key[0]} | {key[1]} | {key[2]} | {v:.2f}× | {lab} | {nv}/{nr} |")
    rep.append("")


# ----------------------------------------------------------------- fig 4
def fig_position_profiles(runs, a, rep):
    panels = [
        ("(a) GPT-2 L, barycenter, γ = 0.1",
         [("A", runs[("orig", "e5_poolA")]), ("D", runs[("orig", "e5_poolD")]),
          ("E", runs[("orig", "e5_poolE")]), ("H", runs[("R4b", "r4b_gpt2_bary_H")])]),
        ("(b) Pythia-1.4b, barycenter, γ = 0.1",
         [("A", runs[("orig", "e2_pythia-1.4b")]), ("D", runs[("R4b", "r4b_e2_pythia-1.4b_D")]),
          ("H", runs[("R4", "r4_e2_pythia-1.4b")])]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    rows = []
    rep.append("## Fig. 4 `position_profiles` (ΔL(γ=0.1)/L0 by position)\n")
    for ax, (title, series) in zip(axes, panels):
        handles, means = [], {}
        any_viol = False
        for pool, run in series:
            gi = int(np.where(np.isclose(run.gammas, 0.1))[0][0])
            pos = np.array(run.positions)
            o = np.argsort(pos)
            pos = pos[o]
            m, lo, hi = boot(run.diffs[o, gi, :])
            m, lo, hi = pct(m, run.L0), pct(lo, run.L0), pct(hi, run.L0)
            F = run.ok[o, gi]
            any_viol |= bool((~F).any())
            handles.append(plot_series(ax, pos, m, lo, hi, F, pool, pool))
            means[pool] = dict(zip(pos.tolist(), m))
            for i in range(len(pos)):
                rows.append([title[:3], pool, run.label, int(pos[i]), bool(F[i]), m[i], lo[i], hi[i], run.L0])
            k = int(np.argmin(m))
            rep.append(f"- {title[:3]} {pool} ({run.label}): best position {pos[k]} at "
                       f"{m[k]:+.4f} % [{lo[k]:+.4f}, {hi[k]:+.4f}]; positions with CI entirely < 0: "
                       f"{int((hi < 0).sum())}/{len(pos)}; violating a constraint at γ=0.1: {int((~F).sum())}.")
        ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
        ax.set_xlabel("insertion position i (new block between i+1 and i+2)")
        panel_title(ax, title)
        if any_viol:  # only when the panel has a hollow point
            handles.append(violates_handle())
        ncol = len(handles) if len(handles) <= 4 else 3
        nrows = -(-len(handles) // ncol)
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, hi_ + (0.22 if nrows == 1 else 0.42) * (hi_ - lo_))
        ax.legend(handles=handles, loc="upper left", ncol=ncol, handlelength=2.0,
                  columnspacing=0.9, handletextpad=0.4)
        pools = list(means)
        rep.append(f"- Spearman ρ between pools, {title[:3]} (over common positions):")
        for i in range(len(pools)):
            for j in range(i + 1, len(pools)):
                common = sorted(set(means[pools[i]]) & set(means[pools[j]]))
                rho, p = spearmanr([means[pools[i]][c] for c in common],
                                   [means[pools[j]][c] for c in common])
                rep.append(f"  - {pools[i]}–{pools[j]}: ρ = {rho:+.3f} (n = {len(common)}, two-sided p = {p:.2g})")
                rows.append([title[:3], f"spearman {pools[i]}-{pools[j]}", "", len(common), "", rho, p, "", ""])
    axes[0].set_ylabel("ΔL / L0 (%)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "position_profiles", a)
    write_csv(os.path.join(a.data_dir, "position_profiles.csv"), rows,
              ["panel", "pool", "run", "position", "constraints_ok", "dL_pct_L0", "ci_lo_pct", "ci_hi_pct",
               "L0_sel"])
    rep.append("  (rows `spearman X-Y` in the CSV: `position` = n, `dL_pct_L0` = ρ, `ci_lo_pct` = p.)\n")


# ----------------------------------------------------------------- fig 5
def ghat_boot(run, small_gamma_max=0.01):
    """As prereg_trajectory_test.top_position_and_slope; CI by resampling
    batches with the top position held fixed."""
    g1 = int(np.argmin(np.abs(run.gammas - 1.0)))
    mean_g1 = run.diffs[:, g1, :].mean(axis=1)
    k = int(np.argmin(mean_g1))
    small = [i for i, g in enumerate(run.gammas) if 0 < g <= small_gamma_max]
    gv = run.gammas[small]
    D = run.diffs[k][small]  # [n_small, nb]
    w = gv / np.sum(gv ** 2)
    slope_batches = (w[:, None] * D).sum(axis=0)  # per-batch slope; mean = ghat
    m, lo, hi = boot(slope_batches)
    return run.positions[k], float(m), float(lo), float(hi), float(mean_g1[k])


def best_feasible(run):
    sel = run.gammas > 0
    M = run.diffs.mean(axis=2)
    M = np.where(run.ok & sel[None, :], M, np.inf)
    p, gi = np.unravel_index(int(np.argmin(M)), M.shape)
    m, lo, hi = boot(run.diffs[p, gi])
    return run.positions[p], float(run.gammas[gi]), pct(m, run.L0), pct(lo, run.L0), pct(hi, run.L0)


def fig_trajectory(runs, a, rep):
    # legend: what the run was (pool A as planned, pool H exploratory), not its name in the repository
    sets = [("A", "R3", "r3_prereg410m_step", "as planned"), ("H", "R4", "r4_prereg410m_step", "exploratory")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    rows = []
    rep.append("## Fig. 5 `trajectory` (Pythia-410m checkpoints)\n")
    txt = []
    h0, h1 = [], []
    for pool, ph, prefix, what in sets:
        rs = sorted([r for (p, n), r in runs.items() if p == ph and n.startswith(prefix)],
                    key=lambda r: r.step)
        steps = np.array([r.step for r in rs], dtype=float)
        G = [ghat_boot(r) for r in rs]
        B = [best_feasible(r) for r in rs]
        gm = np.array([x[1] for x in G]); glo = np.array([x[2] for x in G]); ghi = np.array([x[3] for x in G])
        # Exact one-sided p for H1: tau > 0, from the permutation distribution of tau (nine checkpoints,
        # no ties). The former conversion of the two-sided p (1 - p/2 for tau < 0) left out the
        # probability of the observed value.
        tau, p1 = kendalltau(steps, gm, alternative="greater", method="exact")
        lab = f"{pool}, {what}"
        h0.append(plot_series(axes[0], steps, gm, glo, ghi, np.ones(len(rs), bool), pool, lab))
        bm = np.array([x[2] for x in B]); blo = np.array([x[3] for x in B]); bhi = np.array([x[4] for x in B])
        h1.append(plot_series(axes[1], steps, bm, blo, bhi, np.ones(len(rs), bool), pool, lab))
        txt.append(f"{lab}: τ = {tau:+.3f}, p = {p1:.3f}")
        rep.append(f"- {pool} ({ph}), n = {len(rs)}: Kendall τ(step, ĝ) = {tau:+.4f}, one-sided p (H1: τ>0) = {p1:.4f}.")
        rep.append("  | step | top pos (γ=1) | ĝ [95 % CI] | ΔL@γ=1 | best feasible ΔL/L0 % [CI] (pos, γ) |")
        rep.append("  |---|---|---|---|---|")
        for r, gg, bb in zip(rs, G, B):
            rep.append(f"  | {r.step} | {gg[0]} | {gg[1]:+.4e} [{gg[2]:+.4e}, {gg[3]:+.4e}] | {gg[4]:+.3e} | "
                       f"{bb[2]:+.4f} [{bb[3]:+.4f}, {bb[4]:+.4f}] ({bb[0]}, {bb[1]:g}) |")
            rows.append([pool, ph, r.label, r.step, gg[0], gg[1], gg[2], gg[3], gg[4], bb[0], bb[1],
                         bb[2], bb[3], bb[4], r.L0])
        rows.append([pool, ph, "kendall", "", "", tau, p1, "", "", "", "", "", "", "", ""])
        k = int(np.argmin(bm))
        rep.append(f"  Largest feasible reduction on {pool}: {bm[k]:+.4f} % at step {int(steps[k])}.\n")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("training step")
        ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
    axes[0].set_ylabel("small-γ slope ĝ (nats per unit γ)")
    axes[1].set_ylabel("best feasible ΔL / L0 (%)")
    panel_title(axes[0], "(a) slope ĝ at the γ = 1 top position")
    panel_title(axes[1], "(b) best feasible loss change")
    for h, t in zip(h0, txt):
        h.set_label(t)
    axes[0].legend(handles=h0, loc="lower left", title="Kendall τ, one-sided p",
                   title_fontsize=6.8, alignment="left")
    axes[1].legend(handles=h1, loc="lower left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "trajectory", a)
    write_csv(os.path.join(a.data_dir, "trajectory.csv"), rows,
              ["pool", "phase", "run", "step", "top_pos_g1", "ghat", "ghat_ci_lo", "ghat_ci_hi", "dL_at_g1",
               "best_pos", "best_gamma", "best_dL_pct", "best_ci_lo_pct", "best_ci_hi_pct", "L0_sel"])
    rep.append("ĝ CI: batches resampled with the γ=1 top position held fixed (the estimator itself is "
               "`top_position_and_slope` unchanged; ĝ = mean over batches of the per-batch slope, "
               "which equals the script's value because the fit is linear in ΔL). Rows `kendall`: "
               "`ghat` = τ, `ghat_ci_lo` = one-sided p.\n")


# ----------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)  # ot_depth_runs
    top = os.path.dirname(os.path.dirname(root))  # ScalingPaper
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r2-tgz", default=os.path.join(root, "review/r2/r2_results.tgz"))
    ap.add_argument("--pdf-dir", default=os.path.join(top, "paper/figs"))
    ap.add_argument("--png-dir", default=os.path.join(top, "fig_previews"))
    ap.add_argument("--data-dir", default=os.path.join(here, "data"))
    ap.add_argument("--report", default=os.path.join(top, "figs_report.md"))
    a = ap.parse_args()
    if not os.path.exists(a.r2_tgz):
        sys.exit(f"R2 archive not found: {a.r2_tgz} (pass --r2-tgz)")

    import hashlib
    rep = ["# Figures from R1–R4b: numbers to cross-check\n",
           f"Generated by `ot_depth_runs/figures/make_figures.py`. Bootstrap: 95 % percentile, "
           f"{N_BOOT} resamples over the 25 selection batches, seed {SEED}. ΔL in % of L0_sel.\n",
           "Inputs (sha256):"]
    with tempfile.TemporaryDirectory() as tmp:
        runs = load_runs(root, tmp, a.r2_tgz)
        for f in [a.r2_tgz, os.path.join(root, "review/r345/r345_results.tgz"),
                  os.path.join(root, "review/r4b_r1b/r4b_r1b_results.tgz")]:
            rep.append(f"- `{os.path.relpath(f, root)}`: `{hashlib.sha256(open(f, 'rb').read()).hexdigest()}`")
        worst, n = r5_J_check(tmp)
        rep.append(f"\nJ check: |J(this script) − J saved in R5 `records_*.json`| ≤ {worst:.2e} over {n} records "
                   f"(the code's loss scale is |L0| + eps_L, the formula here uses |L0|).\n")
        fig_gamma_profiles(runs, a, rep)
        fig_J_decomposition(runs, a, rep)
        fig_shortfall(runs, a, rep, r1b_point(tmp))
        fig_position_profiles(runs, a, rep)
        fig_trajectory(runs, a, rep)
    with open(a.report, "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print(f"wrote {a.report}, PDFs to {a.pdf_dir}, PNGs to {a.png_dir}, CSVs to {a.data_dir}")


if __name__ == "__main__":
    main()
