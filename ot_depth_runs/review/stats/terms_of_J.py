#!/usr/bin/env python3
"""Checks behind the paper's account of the terms of J: the appendix on measurements and statistics
("The terms of J") and the appendix on the initial experiments ("How the reference pipeline differs").
Reads stored results only; no model is evaluated.

Usage (from ot_depth_runs/, with $W prepared as in README.md):
    python3 -I review/stats/terms_of_J.py .. "$W"
  REPO      root of the repository (contains ot_depth_runs/ and otbli/)
  EXTRACTS  directory with r1_extract/, r2_extract/, r345_extract/, r4b_extract/

1. Extended pipeline: the stored records follow the definitions. L0 is the mean of the base per-batch
   losses; dL equals loss(gamma) - L0 and the mean of the paired per-batch differences; D_rep scales
   as gamma^2; C_eff is the same at every gamma > 0 of a position; KL = C_eff = 0 at gamma = 0.
2. Reference pipeline. Loss form (Stage B, 25 paired batches): the same, and J and the feasibility
   flags recomputed from eq. (3). Accuracy form (E6): J recomputed with -dacc / (|A0| + eps_L).
3. C_eff in the two pipelines: the four terms of the reference pipeline per model, the value of the
   extended pipeline, and how much each difference lowers it.
4. Drift identity of the four full-scale runs: drift measured at gamma = 0.1 on two batches against
   gamma^2 * D_rep(1).
5. Price of the block in the reference pipeline: the grid points of Stage B (cross-check included)
   and of E6 at which the relative loss reduction (relative accuracy gain in E6) exceeds
   0.5 C_eff + 0.01 gamma^2. For the extended pipeline see count_points.py.
6. Memory of the cached base distribution that KL needs, for GPT-2 Large.
"""
import glob
import json
import os
import sys

import numpy as np

REPO, EXT = sys.argv[1], sys.argv[2]
RES = os.path.join(REPO, "otbli", "results")
# the constants of eq. (3), as in otbli/otbli/config.py
C = dict(lam_L=1.0, lam_KL=0.1, lam_rep=0.05, lam_eff=0.05, lam_g=0.01,
         eps_KL=0.05, eps_rep=0.05, eps_eff=0.10, eps_L=1e-8)


def penalties(r, g):
    return (C["lam_KL"] * r["KL"] / C["eps_KL"] + C["lam_rep"] * r["rep"] / C["eps_rep"]
            + C["lam_eff"] * r["Ceff"] / C["eps_eff"] + C["lam_g"] * g * g)


def short(model):
    return model.split("/")[-1].lower()


def load(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001 - not a result file
        return None


# ----------------------------------------------------------------------------------------------
print("1. EXTENDED PIPELINE: stored records against the definitions")
dirs = sorted(set(os.path.dirname(p) for p in glob.glob(REPO + "/ot_depth_runs/runs/**/summary.json",
                                                       recursive=True))
              | set(os.path.dirname(p) for p in glob.glob(EXT + "/*_extract/runs/*/summary.json")))
st = dict(n=0, cells=0, L0=0.0, dL_loss=0.0, n_npz=0, npz_cells=0, dL_npz=0.0, rep=0.0, n_rep=0,
          ceff=0.0, zero_bad=0, nb=set())
ext_ceff = {}
for d in dirs:
    s = load(d + "/summary.json")
    if not s or "records" not in s or "base_sel_losses" not in s:
        continue
    st["n"] += 1
    b = np.array(s["base_sel_losses"], dtype=np.float64)
    st["nb"].add(len(b))
    L0 = s["L0_sel"]
    st["L0"] = max(st["L0"], abs(L0 - b.mean()))
    cells = {}
    for p, gs in s["records"].items():
        for g, r in gs.items():
            cells[(int(p), float(g))] = r
    if s.get("refine_records") and isinstance(s.get("refined"), dict) and s["refined"].get("i") is not None:
        for g, r in s["refine_records"].items():
            cells.setdefault((int(s["refined"]["i"]), float(g)), r)
    bypos = {}
    for (p, g), r in cells.items():
        if g == 0.0:
            st["zero_bad"] += (r["KL"] != 0.0) + (r["Ceff"] != 0.0)
            continue
        st["cells"] += 1
        st["dL_loss"] = max(st["dL_loss"], abs(r["dL_raw"] - (r["loss"] - L0)))
        ext_ceff.setdefault(short(s["model"]), set()).add(round(r["Ceff"], 7))
        bypos.setdefault(p, []).append(r)
    for rs in bypos.values():
        ce = [r["Ceff"] for r in rs]
        st["ceff"] = max(st["ceff"], max(ce) - min(ce))
        big = [r for r in rs if r["gamma"] >= 0.01 and r["rep"] > 0]
        if len(big) >= 2:
            ref = max(big, key=lambda r: r["gamma"])
            k = ref["rep"] / ref["gamma"] ** 2
            for r in big:
                st["rep"] = max(st["rep"], abs(r["rep"] / r["gamma"] ** 2 / k - 1))
                st["n_rep"] += 1
    npz = d + "/screen.npz"
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=False)
        if {"diffs", "gammas", "positions"} <= set(z.files):
            st["n_npz"] += 1
            for pi, p in enumerate(z["positions"]):
                for gi, g in enumerate(z["gammas"]):
                    r = cells.get((int(p), float(g)))
                    if r is None or float(g) == 0.0:
                        continue
                    st["npz_cells"] += 1
                    st["dL_npz"] = max(st["dL_npz"], abs(float(z["diffs"][pi, gi].mean()) - r["dL_raw"]))
print(f"  screens with full records: {st['n']}; batches per selection pool: {sorted(st['nb'])}; "
      f"grid points (gamma > 0): {st['cells']}")
print(f"  max |L0 - mean of base per-batch losses|            = {st['L0']:.1e}")
print(f"  max |dL - (loss(gamma) - L0)|                       = {st['dL_loss']:.1e}")
print(f"  max |dL - mean of paired per-batch differences|     = {st['dL_npz']:.1e}"
      f"  ({st['n_npz']} screens with screen.npz, {st['npz_cells']} grid points)")
print(f"  max |D_rep(g)/g^2 / (D_rep(g_max)/g_max^2) - 1|     = {st['rep']:.1e}  ({st['n_rep']} grid points, gamma >= 0.01)")
print(f"  max spread of C_eff over gamma > 0 at one position  = {st['ceff']:.1e}")
print(f"  records at gamma = 0 with KL or C_eff not zero      = {st['zero_bad']}")

# ----------------------------------------------------------------------------------------------
print("\n2. REFERENCE PIPELINE: stored records against eq. (3)")


def entries(o):
    """Per-position evaluations of the reference pipeline: dicts with records, paired and L0."""
    if isinstance(o, dict):
        if "records" in o and "paired" in o and "L0" in o:
            yield o
        for v in o.values():
            yield from entries(v)
    elif isinstance(o, list):
        for v in o:
            yield from entries(v)


ref_files = sorted(glob.glob(RES + "/**/*.json", recursive=True))
lt = dict(ent=0, cells=0, L0=0.0, pair=0.0, loss=0.0, norm=0.0, rep=0.0, J=0.0, feas=0, files=set())
at = dict(ent=0, cells=0, norm=0.0, J=0.0, files=set())
for p in ref_files:
    s = load(p)
    if s is None:
        continue
    if isinstance(s, dict) and "L0_sel" in s and "base_sel_losses" in s:
        lt["L0"] = max(lt["L0"], abs(s["L0_sel"] - float(np.mean(s["base_sel_losses"]))))
    for e in entries(s):
        rel = os.path.relpath(p, RES)
        if "A0" in e:                                     # accuracy form (E6)
            at["ent"] += 1
            at["files"].add(rel)
            A0 = e["A0"]
            for g, r in e["records"].items():
                g = float(g)
                if g == 0.0:
                    continue
                at["cells"] += 1
                norm = -r["dacc"] / (abs(A0) + C["eps_L"])
                at["norm"] = max(at["norm"], abs(norm - r["dacc_norm"]))
                at["J"] = max(at["J"], abs(C["lam_L"] * norm + penalties(r, g) - r["J"]))
            continue
        if {len(v) for v in e["paired"].values()} != {25}:  # loss form on 25 paired batches only
            continue
        lt["ent"] += 1
        lt["files"].add(rel)
        L0, d1 = e["L0"], e["drift1"]
        for g, r in e["records"].items():
            g = float(g)
            if g == 0.0:
                continue
            lt["cells"] += 1
            pd = [v for k, v in e["paired"].items() if float(k) == g][0]
            lt["pair"] = max(lt["pair"], abs(float(np.mean(pd)) - r["dL_raw"]))
            lt["loss"] = max(lt["loss"], abs(r["dL_raw"] - (r["loss"] - L0)))
            norm = r["dL_raw"] / (abs(L0) + C["eps_L"])
            lt["norm"] = max(lt["norm"], abs(r["dL_norm"] - norm))
            lt["rep"] = max(lt["rep"], abs(r["rep"] - g * g * d1) / (g * g * d1))
            lt["J"] = max(lt["J"], abs(C["lam_L"] * norm + penalties(r, g) - r["J"]))
            f = (r["loss"] <= L0 and r["KL"] <= C["eps_KL"] and r["rep"] <= C["eps_rep"]
                 and r["Ceff"] <= C["eps_eff"])
            lt["feas"] += (bool(r["feasible"]) != f)
print(f"  loss form: {lt['ent']} positions in {sorted(lt['files'])}; grid points (gamma > 0): {lt['cells']}")
print(f"    max |L0 - mean of base per-batch losses|          = {lt['L0']:.1e}")
print(f"    max |dL - mean of paired per-batch differences|   = {lt['pair']:.1e}")
print(f"    max |dL - (loss(gamma) - L0)|                     = {lt['loss']:.1e}")
print(f"    max |dL_norm - dL/(|L0| + eps_L)|                 = {lt['norm']:.1e}")
print(f"    max relative |D_rep(g) - g^2 D_rep(1)|            = {lt['rep']:.1e}")
print(f"    max |J stored - J from eq. (3)|                   = {lt['J']:.1e}; feasibility flags that differ: {lt['feas']}")
print(f"  accuracy form (E6): {at['ent']} positions in {sorted(at['files'])}; grid points (gamma > 0): {at['cells']}")
print(f"    max |dacc_norm - (-dacc/(|A0| + eps_L))|          = {at['norm']:.1e}")
print(f"    max |J stored - J recomputed|                     = {at['J']:.1e}")

# ----------------------------------------------------------------------------------------------
print("\n3. C_eff IN THE TWO PIPELINES")


def effs(o, out):
    if isinstance(o, dict):
        if "C_eff" in o and all(k in o for k in ("flops", "params", "memory", "latency")):
            out.append(o)
        for v in o.values():
            effs(v, out)
    elif isinstance(o, list):
        for v in o:
            effs(v, out)


ref_eff = {}
for p in ref_files:
    s = load(p)
    if not isinstance(s, dict) or "model" not in s:
        continue
    out = []
    effs(s, out)
    ref_eff.setdefault(short(s["model"]), []).extend(out)
print("  reference pipeline (relative to the base model; latency measured), min-max over runs:")
for m, es in sorted(ref_eff.items()):
    rng = {k: (min(e[k] for e in es), max(e[k] for e in es)) for k in ("flops", "params", "memory", "latency", "C_eff")}
    print(f"    {m:<16} " + "  ".join(f"{k} {a:.4f}-{b:.4f}" for k, (a, b) in rng.items()) + f"  ({len(es)} evaluations)")
print("  extended pipeline (0.75 x block share of the expanded model; latency measured as zero):")
for m, v in sorted(ext_ceff.items()):
    print(f"    {m:<16} C_eff {min(v):.4f}-{max(v):.4f}")
print("  models with both (relative differences; negative = the extended value is lower):")
for m in sorted(set(ref_eff) & set(ext_ceff)):
    es = ref_eff[m]
    ce_x = min(ext_ceff[m])
    share_x = ce_x / 0.75                                   # block share of the expanded model
    ce_r = [e["C_eff"] for e in es]
    par_r = [e["params"] for e in es]
    flo_r = [e["flops"] for e in es]
    print(f"    {m:<16} C_eff {100 * (ce_x / max(ce_r) - 1):+.1f}% to {100 * (ce_x / min(ce_r) - 1):+.1f}%;"
          f"  share of the expanded vs the base model {100 * (share_x / par_r[0] - 1):+.1f}%"
          f" (from the base share: {100 * (1 / (1 + par_r[0]) - 1):+.1f}%);"
          f"  parameter share vs matrix-multiplication (FLOPs) share {100 * (share_x / flo_r[0] - 1):+.1f}%")

# ----------------------------------------------------------------------------------------------
print("\n4. DRIFT IDENTITY OF THE FULL-SCALE RUNS (drift at gamma = 0.1 on two batches vs gamma^2 D_rep(1))")
for p in sorted(glob.glob(RES + "/**/full_scale_*.json", recursive=True)):
    di = load(p)["diagnostics"]["drift_identity"]
    print(f"  {os.path.relpath(p, RES):<42} gamma {di['gamma']}: measured {di['measured']:.4e}"
          f"  predicted {di['predicted']:.4e}  relative difference {100 * di['rel_err']:.2f}%")

# ----------------------------------------------------------------------------------------------
print("\n5. PRICE OF THE BLOCK, REFERENCE PIPELINE (gain > 0.5 C_eff + 0.01 gamma^2 is needed for J < 0)")
for label, form in (("Stage B, cross-check included", "loss"), ("E6 (accuracy form)", "acc")):
    n = above = 0
    best = (0.0, "")
    for p in ref_files:
        s = load(p)
        if s is None:
            continue
        for e in entries(s):
            if (form == "acc") != ("A0" in e):
                continue
            if form == "loss" and {len(v) for v in e["paired"].values()} != {25}:
                continue
            for g, r in e["records"].items():
                g = float(g)
                if g == 0.0:
                    continue
                n += 1
                gain = r["dacc"] / abs(e["A0"]) if form == "acc" else -r["dL_raw"] / abs(e["L0"])
                price = 0.5 * r["Ceff"] + 0.01 * g * g
                above += gain > price
                if gain / price > best[0]:
                    best = (gain / price, f"{os.path.relpath(p, RES)}, position {e['i']}, gamma {g:g}")
    print(f"  {label:<30} grid points {n}; above the price {above}; largest gain / price {best[0]:.2f} ({best[1]})")

# ----------------------------------------------------------------------------------------------
print("\n6. KL CACHE (GPT-2 Large): base distribution over the vocabulary at every position, float32")
V, POS, NB = 50257, 8 * 1024, 25
print(f"  one batch: {V} x {POS} x 4 bytes = {V * POS * 4 / 1e9:.2f} GB; {NB} batches: {NB * V * POS * 4 / 1e9:.1f} GB")
