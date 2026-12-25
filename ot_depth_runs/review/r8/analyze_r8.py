#!/usr/bin/env python3
"""R8 analysis (review/r8/PLAN.md, Sections 6-7). CPU only; run from ot_depth_runs/.

  python review/r8/analyze_r8.py \
      --screen-dirs runs/r8/fwe_sel_otdus,runs/r8/fwe_sel_ours \
      --oos-dir runs/r8/fwe_conf --pile-dir runs/r8/pile_H \
      --preflight review/r8/preflight.json --out review/r8/results

Writes r8_report.md, r8_results.json, r8_cells.csv and, if matplotlib is
available, r8_positions_<pool>.pdf/.png. Verdicts follow PLAN.md Section 7.
C_eff is the value of results/ceff.csv.
"""
import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))       # ot_depth_runs
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "results"))
from ceff import with_ceff  # noqa: E402

ARMS = ("otdus_released", "otdus_aligned", "barycenter", "naive", "copy_next")
LABEL = {"otdus_released": "OT-DUS, released code",
         "otdus_aligned": "OT-DUS, barycentric alignment",
         "barycenter": "barycenter (paper)",
         "naive": "naive average", "copy_next": "copy next"}
COLOR = {"otdus_released": "#2a78d6", "otdus_aligned": "#eb6834",
         "barycenter": "#1baf7a", "naive": "#eda100", "copy_next": "#e87ba4"}
MARKER = {"otdus_released": "o", "otdus_aligned": "s", "barycenter": "^",
          "naive": "D", "copy_next": "v"}
FALLBACK_CFG = dict(lam_L=1.0, lam_KL=0.1, lam_rep=0.05, lam_eff=0.05,
                    lam_gamma=0.01, eps_KL=0.05, eps_rep=0.05, eps_eff=0.10,
                    delta=1e-3, eps_L=1e-8)


def gate_cfg():
    try:
        sys.path.insert(0, os.path.expanduser("~/otbli"))
        from otbli.config import GateConfig
        c = GateConfig()
        cfg = {k: getattr(c, k) for k in FALLBACK_CFG}
        src = "otbli.config.GateConfig"
    except Exception:
        cfg, src = dict(FALLBACK_CFG), "fallback constants (otbli not found)"
    if any(abs(cfg[k] - FALLBACK_CFG[k]) > 1e-15 for k in cfg):
        print("WARNING: GateConfig differs from the constants in PLAN.md")
    return cfg, src


def boot_ci(d, n, seed):
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def J_terms(r, L0, cfg):
    eL = abs(L0) + cfg["eps_L"]
    rest = (cfg["lam_KL"] * r["KL"] / cfg["eps_KL"]
            + cfg["lam_rep"] * r["rep"] / cfg["eps_rep"]
            + cfg["lam_eff"] * r["Ceff"] / cfg["eps_eff"]
            + cfg["lam_gamma"] * r["gamma"] ** 2)
    return cfg["lam_L"] * r["dL_raw"] / eL + rest, rest, eL


def retains(r, L0, cfg):
    """Whether the selection rule keeps the gate of record r against gamma = 0."""
    return bool(r["feasible"] and J_terms(r, L0, cfg)[0] < 0
                and r["dL_raw"] < -cfg["delta"])


def constrained(r, cfg):
    return (r["KL"] <= cfg["eps_KL"] and r["rep"] <= cfg["eps_rep"]
            and r["Ceff"] <= cfg["eps_eff"])


def load_pool_runs(dirs):
    out = {}
    for d in dirs:
        for arm in ARMS:
            p = os.path.join(d, arm, "summary.json")
            if os.path.exists(p):
                if arm in out:
                    sys.exit(f"{arm} found twice ({out[arm]['_dir']}, {d})")
                S = with_ceff(json.load(open(p)))
                S["_dir"] = d
                S["_npz"] = dict(np.load(os.path.join(d, arm, "screen.npz")))
                rp = os.path.join(d, arm, "refine.npz")
                S["_refine"] = dict(np.load(rp)) if os.path.exists(rp) else {}
                meta = os.path.join(d, "run_meta.json")
                S["_meta"] = json.load(open(meta)) if os.path.exists(meta) else {}
                out[arm] = S
    return out


def cells_of(S, cfg):
    """Every evaluated cell: screen grid at every position, plus refine-only
    gammas at refined positions (screen value kept for repeated gammas)."""
    L0 = S["L0_sel"]
    grid = S["grid"]
    rows = []
    for pi, i in enumerate(S["positions"]):
        rec = S["records"][str(i)]
        for gi, g in enumerate(grid):
            rows.append((i, g, rec[f"{g}"], S["_npz"]["diffs"][pi, gi], "screen"))
    for k, rf in (S.get("refine") or {}).items():
        i = int(k)
        for gi, g in enumerate(rf["rgrid"]):
            if g in grid:
                continue
            rows.append((i, g, rf["records"][f"{g}"],
                         S["_refine"][f"diffs_i{i}"][gi], "refine"))
    out = []
    for i, g, r, d, src in rows:
        Jv, rest, eL = J_terms(r, L0, cfg)
        out.append(dict(i=i, gamma=g, source=src, loss=r["loss"],
                        dL=r["dL_raw"], rel=r["dL_raw"] / L0, KL=r["KL"],
                        rep=r["rep"], Ceff=r["Ceff"],
                        feasible=bool(r["feasible"]),
                        constrained=bool(constrained(r, cfg)), J=Jv,
                        dL_breakeven=-rest * eL / cfg["lam_L"],
                        _diffs=np.asarray(d)))
    return out


def nanmed(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def top_half(n_blocks):
    return set(range(n_blocks // 2 - 1, n_blocks - 1))


def fmt(x, f="{:+.3e}"):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f.format(x)


def pool_tables(runs, cfg):
    res = {}
    for arm, S in runs.items():
        C = cells_of(S, cfg)
        L0 = S["L0_sel"]
        n_blocks = S["blocks"]
        th = top_half(n_blocks)
        pos_cells = [c for c in C if c["gamma"] > 0]
        cons = [c for c in pos_cells if c["constrained"]]
        # P1
        Jc = [c for c in cons if math.isfinite(c["J"])]
        jmin = min(Jc, key=lambda c: c["J"]) if Jc else None
        cost_terms = [cfg["lam_eff"] * S["records"][str(i)]["1.0"]["Ceff"]
                      / cfg["eps_eff"] for i in S["positions"]
                      if "1.0" in S["records"][str(i)]]
        # S1 shortfall
        imp = [c for c in cons if c["dL"] < 0]
        short = (min(c["dL_breakeven"] / c["dL"] for c in imp) if imp else None)
        best_top = min((c for c in cons if c["i"] in th), key=lambda c: c["dL"],
                       default=None)
        # S3 harm at gamma = 1
        g1 = [c for c in C if c["gamma"] == 1.0 and c["source"] == "screen"]
        g1_top = [c for c in g1 if c["i"] in th]
        lo = S.get("loss_only")
        res[arm] = dict(
            L0=L0, n_positions=len(S["positions"]), n_blocks=n_blocks,
            retained_screen=S.get("n_retained_screen"),
            retained_refine=S.get("n_retained_refine"),
            refine_at=S.get("refine_at"), J_selection=S.get("J_selection"),
            J_min=(dict(i=jmin["i"], gamma=jmin["gamma"], J=jmin["J"],
                        dL=jmin["dL"]) if jmin else None),
            cost_term_median=(float(np.median(cost_terms)) if cost_terms
                              else None),
            loss_only=lo, shortfall_min=short,
            best_top_half=(dict(i=best_top["i"], gamma=best_top["gamma"],
                                dL=best_top["dL"], rel=best_top["rel"])
                           if best_top else None),
            harm_g1=dict(
                mean_rel=(float(np.mean([c["rel"] for c in g1])) if g1 else None),
                mean_rel_top=(float(np.mean([c["rel"] for c in g1_top]))
                              if g1_top else None),
                n_negative=sum(c["dL"] < 0 for c in g1),
                best_rel=(min(c["rel"] for c in g1) if g1 else None),
                worst_rel=(max(c["rel"] for c in g1) if g1 else None),
                median_KL=(float(np.median([c["KL"] for c in g1])) if g1
                           else None),
                n_constrained=sum(c["constrained"] for c in g1)),
            per_position=[dict(
                i=i,
                rel_g1=next((c["rel"] for c in g1 if c["i"] == i), None),
                KL_g1=next((c["KL"] for c in g1 if c["i"] == i), None),
                best_rel_constrained=min((c["rel"] for c in cons if c["i"] == i),
                                         default=None))
                for i in S["positions"]],
            _cells=C)
    return res


def figure(tab, tag, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available: no figure")
        return None
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    any_arm = next(iter(tab.values()))
    th = sorted(top_half(any_arm["n_blocks"]))
    for ax, key, title in (
            (axes[0], "rel_g1", r"(a) full strength, $\gamma=1$"),
            (axes[1], "best_rel_constrained",
             r"(b) best constrained $\gamma>0$ (loss only)")):
        ax.axvspan(th[0] - 0.5, th[-1] + 0.5, color="#ecebe7", lw=0, zorder=0)
        ax.axhline(0, color="#8a8984", lw=0.8, zorder=1)
        for arm in ARMS:
            if arm not in tab:
                continue
            pp = tab[arm]["per_position"]
            xs = [p["i"] for p in pp if p[key] is not None]
            ys = [100 * p[key] for p in pp if p[key] is not None]
            ax.plot(xs, ys, color=COLOR[arm], marker=MARKER[arm], ms=3.5,
                    lw=1.2, label=LABEL[arm], zorder=3)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xlabel("insertion position i (after block i, 0-indexed)")
        ax.set_ylabel(r"$\Delta L / L_0$ (%)")
        ax.grid(axis="y", color="#e2e1dc", lw=0.5)
    axes[0].text(th[0] - 0.3, axes[0].get_ylim()[1], "top half",
                 va="top", fontsize=7, color="#52514e")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(out, f"r8_positions_{tag}.{ext}")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen-dirs", required=True)
    ap.add_argument("--oos-dir", default=None)
    ap.add_argument("--pile-dir", default=None)
    ap.add_argument("--preflight", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg, cfg_src = gate_cfg()

    pools = {"primary": load_pool_runs([s for s in a.screen_dirs.split(",") if s])}
    if a.pile_dir and os.path.isdir(a.pile_dir):
        pools["pile"] = load_pool_runs([a.pile_dir])
    tabs = {k: pool_tables(v, cfg) for k, v in pools.items() if v}
    oos = (json.load(open(os.path.join(a.oos_dir, "oos.json")))
           if a.oos_dir and os.path.exists(os.path.join(a.oos_dir, "oos.json"))
           else None)
    if oos:
        with_ceff(oos, next(iter(pools["primary"].values()))["model"])
        for e in oos["arms"].values():
            for c in (e.get("lossonly"), e.get("J")):
                if c and c["gamma"] > 0:
                    c["J_retains_on_conf"] = retains(
                        c["records"][f"{c['gamma']}"], oos["L0_conf"], cfg)
    pre = (json.load(open(a.preflight))
           if a.preflight and os.path.exists(a.preflight) else None)

    # ---- cells CSV -----------------------------------------------------------
    with open(os.path.join(a.out, "r8_cells.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pool", "pool_tag", "arm", "i", "gamma", "source", "loss",
                    "dL", "rel", "KL", "rep", "Ceff", "feasible", "constrained",
                    "J", "dL_breakeven"])
        for pk, tab in tabs.items():
            for arm, T in tab.items():
                tagname = pools[pk][arm]["pool_tag"]
                for c in T["_cells"]:
                    w.writerow([pk, tagname, arm, c["i"], c["gamma"], c["source"],
                                c["loss"], c["dL"], c["rel"], c["KL"], c["rep"],
                                c["Ceff"], c["feasible"], c["constrained"],
                                c["J"], c["dL_breakeven"]])

    # ---- verdicts (PLAN.md Section 7) ----------------------------------------
    verdicts = []
    prim = tabs.get("primary", {})
    n_ret = {arm: (T["retained_screen"] or 0) + (T["retained_refine"] or 0)
             for arm, T in prim.items()}
    if prim and all(v == 0 for v in n_ret.values()):
        verdicts.append("NULL REPLICATES: no arm retains a gate under J on the "
                        "selection pool (screen and refinement).")
    elif prim:
        verdicts.append("A GATE IS RETAINED under J in: " + ", ".join(
            f"{k} ({v})" for k, v in n_ret.items() if v) +
            " -- see the locked confirmation in S2.")
    if oos:
        for arm, e in oos["arms"].items():
            if "J" in e:
                verdicts.append(f"{arm}: J-retained cell "
                                f"{'CONFIRMED' if e['J']['confirmed'] else 'NOT confirmed'}"
                                " on the confirmation pool.")
        for p in oos["pairs"]:
            if p["primary"]:
                v = {"first better": f"{p['first']} better than {p['second']}",
                     "first worse": f"{p['first']} worse than {p['second']}"
                     }.get(p["verdict"], f"{p['first']} vs {p['second']}: no "
                           "material difference")
                verdicts.append(f"S2 (primary contrast, confirmation pool): {v}"
                                f" (mean difference {p['mean']:+.2e} nats, 95% "
                                f"CI [{p['ci'][0]:+.2e}, {p['ci'][1]:+.2e}]).")

    # ---- figures ---------------------------------------------------------------
    figs = {}
    for pk, tab in tabs.items():
        p = figure(tab, pk, a.out)
        if p:
            figs[pk] = p

    # ---- report ----------------------------------------------------------------
    L = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L.append(f"# R8 results: Llama-3.2-1B, training-free gated insertion\n")
    L.append(f"Generated {now} by review/r8/analyze_r8.py. J constants: "
             f"{cfg_src}. Plan: review/r8/PLAN.md.\n")
    L.append("## Verdicts (PLAN.md Section 7)\n")
    L += [f"- {v}" for v in verdicts] + [""]
    L.append("## Inputs\n")
    L.append("| pool | arm | pool sha256 | L0 | revision | plan sha256 | git |")
    L.append("|---|---|---|---|---|---|---|")
    for pk, runs in pools.items():
        for arm, S in runs.items():
            L.append(f"| {S['pool_tag']} | {arm} | {S['pool_sha256'][:12]} | "
                     f"{S['L0_sel']:.5f} | {str(S.get('revision'))[:12]} | "
                     f"{str(S.get('plan_sha256'))[:12]} | "
                     f"{str(S['_meta'].get('git_head'))[:10]} |")
    L.append("")
    l0s = {(S["pool_tag"], arm): S["L0_sel"] for runs in pools.values()
           for arm, S in runs.items()}
    v6 = {}
    for (tag, arm), v in l0s.items():
        v6.setdefault(tag, []).append(v)
    L.append("## V6. L0 agreement across jobs\n")
    for tag, vals in v6.items():
        spread = max(vals) - min(vals)
        L.append(f"- {tag}: L0 = {vals[0]:.6f}, spread over {len(vals)} arm "
                 f"summaries {spread:.1e} "
                 f"({'OK' if spread <= 1e-6 else 'FAIL: > 1e-6'})")
    L.append("")
    if pre:
        L.append("## Checks (preflight)\n")
        L.append(f"Passed: **{pre.get('passed')}**; forward pass "
                 f"{pre.get('timing', {}).get('forward_s', float('nan')):.3f} s.\n")
        L.append("| check | ok |")
        L.append("|---|---|")
        for k, v in pre["checks"].items():
            extra = ""
            if k == "V5b_cpu_vs_gpu":
                extra = f" (worst relative difference {v['worst_rel']:.1e})"
            L.append(f"| {k} | {v['ok']}{extra} |")
        L.append("")
    for pk, tab in tabs.items():
        hdr = ("Primary pool" if pk == "primary"
               else "Exploratory pool (no confirmation)")
        tagname = next(iter(pools[pk].values()))["pool_tag"]
        L.append(f"## {hdr}: {tagname}\n")
        L.append("### P1. Gates retained under J\n")
        L.append("| arm | positions | retained (screen) | retained (refine) | "
                 "min J over constrained γ>0 | at (i, γ) | cost term "
                 "λ_eff·C_eff/ε_eff |")
        L.append("|---|---|---|---|---|---|---|")
        for arm in ARMS:
            if arm not in tab:
                continue
            T = tab[arm]
            jm = T["J_min"]
            L.append(f"| {arm} | {T['n_positions']} | {T['retained_screen']} | "
                     f"{T['retained_refine']} | "
                     f"{fmt(jm['J'] if jm else None, '{:+.4f}')} | "
                     f"{(jm['i'], jm['gamma']) if jm else '–'} | "
                     f"{fmt(T['cost_term_median'], '{:.4f}')} |")
        L.append("")
        L.append("### S1. Best constrained loss-only cell (selection pool)\n")
        L.append("| arm | (i, γ) | ΔL (nats) | ΔL/L0 | 95% CI | shortfall | "
                 "best in top half (i, γ, ΔL/L0) |")
        L.append("|---|---|---|---|---|---|---|")
        for arm in ARMS:
            if arm not in tab:
                continue
            T = tab[arm]
            lo = T["loss_only"]
            bt = T["best_top_half"]
            L.append(
                f"| {arm} | {(lo['i'], lo['gamma']) if lo else 'none (γ=0)'} | "
                f"{fmt(lo['dL_sel'] if lo else None)} | "
                f"{fmt(100*lo['rel'] if lo else None, '{:+.3f}%')} | "
                f"{('[' + fmt(lo['ci'][0]) + ', ' + fmt(lo['ci'][1]) + ']') if lo else '–'} | "
                f"{fmt(T['shortfall_min'], '{:.1f}×')} | "
                f"{('i=%d, γ=%g, %s' % (bt['i'], bt['gamma'], fmt(100*bt['rel'], '{:+.3f}%'))) if bt else '–'} |")
        L.append("")
        L.append("### S3. Full strength (γ = 1)\n")
        L.append("| arm | mean ΔL/L0 (all) | mean ΔL/L0 (top half) | positions "
                 "with ΔL<0 | best | worst | median KL | constrained cells |")
        L.append("|---|---|---|---|---|---|---|---|")
        for arm in ARMS:
            if arm not in tab:
                continue
            h = tab[arm]["harm_g1"]
            L.append(f"| {arm} | {fmt(100*h['mean_rel'] if h['mean_rel'] is not None else None, '{:+.2f}%')} | "
                     f"{fmt(100*h['mean_rel_top'] if h['mean_rel_top'] is not None else None, '{:+.2f}%')} | "
                     f"{h['n_negative']}/{tab[arm]['n_positions']} | "
                     f"{fmt(100*h['best_rel'] if h['best_rel'] is not None else None, '{:+.2f}%')} | "
                     f"{fmt(100*h['worst_rel'] if h['worst_rel'] is not None else None, '{:+.2f}%')} | "
                     f"{fmt(h['median_KL'], '{:.3g}')} | {h['n_constrained']} |")
        L.append("")
        if pk in figs:
            L.append(f"Figure: `{os.path.basename(figs[pk][0])}`.\n")
    if oos:
        L.append(f"## S2. Out-of-sample: {oos['pool_tag']} "
                 f"({oos['n_batches']} batches, L0 = {oos['L0_conf']:.5f})\n")
        L.append("| arm | locked (i, γ) | ΔL_conf | ΔL/L0 | 95% CI | p (one-sided) "
                 "| KL | feasible | J retains on conf | ΔL at γ=1 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for arm in ARMS:
            e = oos["arms"].get(arm, {}).get("lossonly")
            if e is None:
                continue
            if e.get("i") is None:
                L.append(f"| {arm} | none (γ = 0) | 0 | 0 | – | – | – | – | – | – |")
                continue
            g1 = e["dL_conf"] if e["gamma"] == 1.0 else e.get("dL_conf_g1.0")
            L.append(f"| {arm} | ({e['i']}, {e['gamma']}) | {fmt(e['dL_conf'])} | "
                     f"{fmt(100*e['rel_conf'], '{:+.3f}%')} | "
                     f"[{fmt(e['ci'][0])}, {fmt(e['ci'][1])}] | "
                     f"{fmt(e['p_one_sided'], '{:.3g}')} | {fmt(e['KL'], '{:.2e}')} | "
                     f"{e['feasible']} | {e['J_retains_on_conf']} | {fmt(g1)} |")
        L.append("")
        L.append("Paired differences (first − second; negative = first lower "
                 "loss); 10,000 resamples over batches; δ = "
                 f"{oos['delta']:g} nats.\n")
        L.append("| first | second | mean (nats) | ΔL/L0 | 95% CI | verdict | primary |")
        L.append("|---|---|---|---|---|---|---|")
        for p in oos["pairs"]:
            L.append(f"| {p['first']} | {p['second']} | {fmt(p['mean'])} | "
                     f"{fmt(100*p['rel'], '{:+.3f}%')} | "
                     f"[{fmt(p['ci'][0])}, {fmt(p['ci'][1])}] | {p['verdict']} | "
                     f"{'yes' if p['primary'] else ''} |")
        L.append("")
    # S4: OT-DUS diagnostics
    diag = None
    for S in pools.get("primary", {}).values():
        dp = os.path.join(S["_dir"], "otdus_diagnostics.json")
        if os.path.exists(dp):
            diag = json.load(open(dp))
    if diag is None and pre:
        diag = pre.get("V5_otdus_diagnostics")
    s4 = {}
    if diag:
        for i, di in diag.items():
            for ck, d in di.get("plans", {}).items():
                s = s4.setdefault(ck, dict(niter=[], numerr=0, nonconv=0,
                                           coldev=[], underflow=[], eff=[]))
                s["niter"].append(d["niter"])
                s["numerr"] += int(d["numerical_error_break"])
                s["nonconv"] += int(d["not_converged"])
                s["coldev"].append(d["col_marginal_maxdev"])
                s["underflow"].append(d["kernel_underflow_frac"])
                s["eff"].append(d["eff_sources_median"])
        L.append("## S4. OT-DUS plan diagnostics (all positions)\n")
        L.append("| plan | n | median iterations | numerical-error stops | "
                 "not converged | median max column-marginal dev | median "
                 "kernel underflow | median effective sources |")
        L.append("|---|---|---|---|---|---|---|---|")
        for ck in sorted(s4):
            s = s4[ck]
            L.append(f"| {ck} | {len(s['niter'])} | {np.median(s['niter']):.0f} | "
                     f"{s['numerr']} | {s['nonconv']} | "
                     f"{np.median(s['coldev']):.2e} | "
                     f"{np.median(s['underflow']):.2e} | {np.median(s['eff']):.1f} |")
        L.append("")
        fz = {}
        for i, di in diag.items():
            for var in ("released", "aligned"):
                for key, d in di.get(var, {}).items():
                    if key.startswith("_"):
                        continue
                    z = fz.setdefault((key, var), dict(a=[], f=[], c=[]))
                    z["a"].append(d.get("aligned_over_prev_norm", float("nan")))
                    z["f"].append(d["fused_over_next_norm"])
                    z["c"].append(d["cos_fused_next"])
        nfb = sum(sum((di.get("aligned", {}).get(
            "_identity_fallback_columns") or {}).values()) for di in diag.values())
        L.append(f"Identity-fallback columns in the aligned variant (zero-mass "
                 f"plan columns), all positions and tensors: {nfb}.\n")
        L.append("| tensor | variant | median ‖aligned W1‖/‖W1‖ | median "
                 "‖fused‖/‖W2‖ | median cos(fused, W2) |")
        L.append("|---|---|---|---|---|")
        for (key, var) in sorted(fz):
            z = fz[(key, var)]
            L.append(f"| {key} | {var} | {nanmed(z['a']):.3g} | "
                     f"{nanmed(z['f']):.3f} | {nanmed(z['c']):.3f} |")
        L.append("")

    report = "\n".join(L) + "\n"
    open(os.path.join(a.out, "r8_report.md"), "w").write(report)
    clean = {pk: {arm: {k: v for k, v in T.items() if not k.startswith("_")}
                  for arm, T in tab.items()} for pk, tab in tabs.items()}
    json.dump(dict(generated_utc=now, cfg=cfg, cfg_source=cfg_src,
                   verdicts=verdicts, tables=clean,
                   oos=({k: v for k, v in oos.items() if k != "base_losses"}
                        if oos else None),
                   s4_plans={k: {kk: (float(np.median(vv)) if isinstance(vv, list)
                                      else vv) for kk, vv in v.items()}
                             for k, v in s4.items()},
                   figures=figs),
              open(os.path.join(a.out, "r8_results.json"), "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(report)


if __name__ == "__main__":
    main()
