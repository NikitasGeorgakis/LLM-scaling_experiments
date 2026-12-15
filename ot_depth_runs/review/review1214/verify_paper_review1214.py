#!/usr/bin/env python3
"""Corrections of 15 Dec 2026 to the paper (external review of 14 Dec 2026): every new number
that the corrections put in the paper, recomputed from the files of this repository, and, if the
paper source is given, each statement checked against the recomputed value.

usage: python3 -I verify_paper_review1214.py <repository root> [<main.tex>] [--out <facts.json>]

Reads only files of the repository (archives are unpacked into a temporary directory). CPU only,
about a minute. The paper source is not part of the repository.
"""
import csv, itertools, json, math, os, re, sys, tarfile, tempfile
import numpy as np

ROOT = sys.argv[1]
TEX = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
OTD = os.path.join(ROOT, "ot_depth_runs")
F = {}          # recomputed facts
ok = True
checks = []

def unpack(rel, tmp):
    d = os.path.join(tmp, os.path.basename(rel).split(".")[0]); os.makedirs(d)
    with tarfile.open(os.path.join(OTD, rel)) as t:
        for m in t.getmembers():
            assert not (m.name.startswith("/") or ".." in m.name.split("/")), m.name
        t.extractall(d, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(d)
    return d

def r(x, k): return f"{x:.{k}f}"

with tempfile.TemporaryDirectory() as tmp:
    R2 = unpack("review/r2/r2_results.tgz", tmp)
    R345 = unpack("review/r345/r345_results.tgz", tmp)
    R4B = unpack("review/r4b_r1b/r4b_r1b_results.tgz", tmp)

    # ---------------------------------------------------------------- 1. prices of compute (corr. 5)
    d = 1280; blk = 12 * d * d + 13 * d; nonemb = 36 * blk + 2 * d; total = nonemb + 50257 * d + 1024 * d
    ceff = json.load(open(os.path.join(OTD, "runs/r9/r1b_kl/C_r1b.json")))["Ceff"]       # 0.018594, as run
    c_run = 0.5 * ceff
    lat = json.load(open(os.path.join(R2, "runs/r2_latency/gpt2-large_copy_next_p34.json")))
    lat_vs_base = float(np.median(lat["times_gamma1_s"]) / np.median(lat["times_base_s"]) - 1)
    ceff_vs_base_full = 0.75 * blk / total + 0.25 * lat_vs_base
    L0 = {"C": json.load(open(os.path.join(OTD, "runs/r9/r1b_kl/C_r1b.json")))["L0"]}
    for p in "ADE":
        L0[p] = json.load(open(os.path.join(OTD, f"review/r1/runs/r1_copy_next_p34_{p}/summary.json")))["L0_sel"]
    al, A = 0.34, 406.4
    hoff = {}
    for name, N, frac in (("nonemb", nonemb, blk / nonemb), ("total", total, blk / total)):
        dL = al * A * N ** (-al) * frac
        hoff[name] = {"dL": dL, **{p: {"pct": 100 * dL / L0[p], "m": dL / L0[p] / c_run} for p in L0}}
    pcts = [hoff[n][p]["pct"] for n in hoff for p in L0]; ms = [hoff[n][p]["m"] for n in hoff for p in L0]
    F["prices_hoff_by_pool"] = {n: {p: hoff[n][p]["m"] for p in L0} for n in hoff}
    kap = 0.076 / 36
    c_lat = 0.5 * 0.0255                       # C_eff of the reference pipeline (with latency), Section 3.1
    F["prices"] = {"block_params": blk, "nonemb": nonemb, "total": total, "L0": L0, "Ceff_as_run": ceff,
                   "hoffmann_dL_nats": [hoff["total"]["dL"], hoff["nonemb"]["dL"]],
                   "hoffmann_pct_range": [min(pcts), max(pcts)], "hoffmann_m_range": [min(ms), max(ms)],
                   "kaplan_rel": kap, "kaplan_m": kap / c_run,
                   "steeper_kaplan": [c_run / kap, c_lat / kap],
                   "steeper_hoffmann": [c_run / (max(pcts) / 100), c_lat / (min(pcts) / 100)],
                   "latency_vs_base": lat_vs_base, "Ceff_fully_vs_base": ceff_vs_base_full}

    # ---------------------------------------------------------------- 2. break-even multiplier of R1b, first batch (corr. 5)
    z = np.load(os.path.join(OTD, "runs/r9/r1b_kl/C_r1b_per_batch.npz"))
    base = z["base"].astype(np.float64); dd = z["loss"][0].astype(np.float64) - base
    kl1, rep1, g = float(z["kl"][0][0]), float(z["rep"][0][0]), float(z["gammas"][0])
    P1 = 2 * kl1 + rep1 + 0.01 * g * g
    mstar = lambda dm, l0: (-dm / (abs(l0) + 1e-8) - P1) / c_run
    rng = np.random.default_rng(0); idx = rng.integers(0, dd.size, size=(10000, dd.size))
    mb = np.array([mstar(dd[i].mean(), base[i].mean()) for i in idx])
    F["r1b_mstar_first"] = {"m": mstar(dd.mean(), base.mean()), "ci": [float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))],
                            "p_below_kaplan": float((mb < kap / c_run).mean())}
    kf = json.load(open(os.path.join(OTD, "review/r9/analysis/outputs/r1b_kl_facts.json")))["facts"]
    F["r1b_mstar_all"] = {"m": kf["C_r1b"]["screen"]["break_even_all"], "ci": kf["C_r1b"]["rows"]["0.1"]["m_star_all_ci"]}
    F["mstar_by_pool"] = {p: {"first": kf[k]["screen"]["break_even_first"], "all": kf[k]["screen"]["break_even_all"]}
                          for p, k in (("A", "A_r1"), ("D", "D_r1"), ("E", "E_r1"), ("C", "C_r1b"))}

    # ---------------------------------------------------------------- 3. R8: simultaneous bounds (corr. 7), counts (corr. 1), copy (corr. 6)
    def r8cells(sub):
        out = []
        for a in sub:
            dd_ = os.path.join(OTD, "runs/r8", a); s = json.load(open(dd_ + "/summary.json"))
            zz = np.load(dd_ + "/screen.npz", allow_pickle=False)
            gam = [float(x) for x in zz["gammas"]]; pos = [int(x) for x in zz["positions"]]
            for pi, p in enumerate(pos):
                for gi, gg in enumerate(gam):
                    if gg > 0: out.append(zz["diffs"][pi, gi])
            if os.path.exists(dd_ + "/refine.npz"):
                Rz = np.load(dd_ + "/refine.npz", allow_pickle=False)
                for key in [k for k in Rz.files if k.startswith("diffs_i")]:
                    i = key.split("_i")[1]; rg = [float(x) for x in Rz["rgrid_i" + i]]
                    for k, gg in enumerate(rg):
                        if gg > 0 and gg not in gam: out.append(Rz[key][k])
        return np.array(out, dtype=np.float64), s["L0_sel"]
    rng = np.random.default_rng(0)
    for tag, sub in (("primary", ["fwe_sel_otdus/otdus_released", "fwe_sel_otdus/otdus_aligned", "fwe_sel_ours/barycenter",
                                  "fwe_sel_ours/naive", "fwe_sel_ours/copy_next"]),
                     ("pile", ["pile_H/otdus_released", "pile_H/otdus_aligned", "pile_H/barycenter", "pile_H/naive",
                               "pile_H/copy_next"])):
        D, l0 = r8cells(sub); n = D.shape[1]; m = D.mean(1); se = D.std(1, ddof=1) / np.sqrt(n); Dc = D - m[:, None]
        maxs = np.empty(10000)
        for s0 in range(0, 10000, 250):
            ii = rng.integers(0, n, size=(250, n)); X = Dc[:, ii]; sb = X.std(2, ddof=1) / np.sqrt(n)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(sb > 0, X.mean(2) / sb, 0.0)
            maxs[s0:s0 + 250] = t.max(0)
        q = np.quantile(maxs, 0.95); lower = m - q * se
        F[f"r8_{tag}"] = {"cells": int(D.shape[0]), "min_lower_nats": float(lower.min()), "min_lower_pct": float(100 * lower.min() / l0)}
    cells = list(csv.DictReader(open(os.path.join(OTD, "review/r8/results/r8_cells.csv"))))
    prim = [c for c in cells if c["pool"] == "primary" and float(c["gamma"]) > 0]
    ref = [c for c in prim if c["source"] == "refine"]
    F["r8_counts"] = {"primary_gt0": len(prim), "screen": sum(c["source"] == "screen" for c in prim), "refine": len(ref),
                      "refined_cells": len({(c["arm"], c["i"]) for c in ref}),
                      "new_gammas": sorted({float(c["gamma"]) for c in ref})}
    oos = json.load(open(os.path.join(OTD, "runs/r8/fwe_conf/oos.json")))
    cn = oos["arms"]["copy_next"]["lossonly"]
    F["r8_copy_oos"] = {"d": cn["dL_conf"], "share_of_delta": abs(cn["dL_conf"]) / 1e-3,
                        "ci_pct": [100 * x / oos["L0_conf"] for x in cn["ci"]]}

    # ---------------------------------------------------------------- 4. R8 alignment diagnostics (corr. 16; R8 files only)
    dg = json.load(open(os.path.join(OTD, "runs/r8/fwe_sel_otdus/otdus_diagnostics.json")))
    P7 = ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
          "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
    dev = {}
    for k in P7:
        best = 0.0
        for p in dg:
            v = dg[p]["released"][k]
            if "gate" in k or "up_proj" in k:      # |fused/next - 1/2| is at machine precision: use the aligned norm
                x = v["aligned_over_prev_norm"]    # ||W1|| ~ ||W2||; bound, not the law of cosines
            else:
                rr, c = v["fused_over_next_norm"], v["cos_aligned_next"]
                x = -c + math.sqrt(max(c * c - 1 + 4 * rr * rr, 0.0))
            best = max(best, x / 2)
        dev[k.split(".")[1]] = best
    stops = sorted((int(p), k.split("|")[0].split(".")[1]) for p in dg for k, v in dg[p]["plans"].items()
                   if v.get("numerical_error_break") and k.endswith("|released") or (v.get("numerical_error_break") and k.endswith("|shared")))
    at_it0 = all(v["niter"] == 0 for p in dg for k, v in dg[p]["plans"].items() if v.get("numerical_error_break"))
    stop_ratio = [dg[str(p)]["released"][f"mlp.{k}.weight"]["aligned_over_prev_norm"] for p, k in stops]
    F["r8_diag"] = {"max_dev_half": dev, "max_dev_all": max(dev.values()), "stops": stops, "stops_at_iteration_0": at_it0,
                    "aligned_ratio_at_stops": [min(stop_ratio), max(stop_ratio)]}

    # ---------------------------------------------------------------- 5. Kendall, exact one-sided p (corr. 2)
    def p_exact_ge(tau, n=9):
        M = n * (n - 1) // 2; S0 = round(tau * M); cnt = 0; tot = 0
        for perm in itertools.permutations(range(n)):
            s = sum(1 if perm[j] > perm[i] else -1 for i in range(n) for j in range(i + 1, n))
            cnt += s >= S0; tot += 1
        return cnt / tot
    tr = list(csv.DictReader(open(os.path.join(OTD, "figures/data/trajectory.csv"))))
    kend = {}
    for pool in ("A", "H"):
        rows = [x for x in tr if x["pool"] == pool and x["run"] != "kendall"]
        steps = [float(x["step"]) for x in rows]; gh = [float(x["ghat"]) for x in rows]
        conc = sum(np.sign((steps[j] - steps[i]) * (gh[j] - gh[i])) for i in range(9) for j in range(i + 1, 9))
        tau = conc / 36; kend[pool] = {"tau": tau, "p": p_exact_ge(tau),
                                       "csv": float([x for x in tr if x["pool"] == pool and x["run"] == "kendall"][0]["ghat_ci_lo"])}
    kend["first_execution"] = {"tau": -24 / 36, "p": p_exact_ge(-24 / 36)}
    F["kendall"] = kend

    # ---------------------------------------------------------------- 6. Pythia on D (corr. 9), 529 cells (corr. 18)
    dpool = {}
    for mname in ("410m", "1.4b"):
        zz = np.load(os.path.join(R4B, f"runs/r4b_e2_pythia-{mname}_D/screen.npz"), allow_pickle=False)
        L0d = json.load(open(os.path.join(R4B, f"runs/r4b_e2_pythia-{mname}_D/summary.json")))["L0_sel"]
        mean = zz["diffs"].astype(np.float64).mean(-1); fe = zz["feasible"].astype(bool); gg = zz["gammas"]
        mask = fe & (gg[None, :] > 0) & (mean < 0)
        dpool[mname] = {"cells_neg": int(mask.sum()), "most_negative_nats": float(mean[mask].min()),
                        "pct": float(-100 * mean[mask].min() / L0d)}
    F["pythia_D"] = dpool
    def g1_positive(path):
        zz = np.load(path, allow_pickle=False); gg = [float(x) for x in zz["gammas"]]; gi = gg.index(1.0)
        return zz["diffs"].shape[0], bool((zz["diffs"][:, gi, :].mean(-1) > 0).all())
    groups = {"R3": sorted(os.path.join(R345, "runs", x, "screen.npz") for x in os.listdir(os.path.join(R345, "runs")) if x.startswith("r3_prereg410m_step")),
              "R4_sizes": sorted(os.path.join(R345, "runs", x, "screen.npz") for x in os.listdir(os.path.join(R345, "runs")) if x.startswith("r4_e2_pythia-")),
              "R4_steps": sorted(os.path.join(R345, "runs", x, "screen.npz") for x in os.listdir(os.path.join(R345, "runs")) if x.startswith("r4_prereg410m_step")),
              "R4b_D": [os.path.join(R4B, f"runs/r4b_e2_pythia-{m}_D/screen.npz") for m in ("410m", "1.4b")]}
    cnt = {k: [g1_positive(p) for p in v] for k, v in groups.items()}
    n552 = sum(n for v in cnt.values() for n, _ in v)
    dup = np.load(os.path.join(R345, "runs/r4_e2_pythia-410m/screen.npz"))["diffs"]
    dup2 = np.load(os.path.join(R345, "runs/r4_prereg410m_step143000/screen.npz"))["diffs"]
    F["pythia_full_grid"] = {"cells_listed": n552, "duplicate_410m_final_on_H": bool(np.array_equal(dup, dup2)),
                             "distinct": n552 - (dup.shape[0] if np.array_equal(dup, dup2) else 0),
                             "all_increase_at_gamma1": all(b for v in cnt.values() for _, b in v)}

    # ---------------------------------------------------------------- 7. GPT-2 Large barycenter on H: max-t (corr. 22)
    zz = np.load(os.path.join(R4B, "runs/r4b_gpt2_bary_H/screen.npz"), allow_pickle=False)
    gam = [float(x) for x in zz["gammas"]]; gi = gam.index(0.1); D = zz["diffs"][:, gi, :].astype(np.float64)
    rng = np.random.default_rng(0); n = D.shape[1]; pt = 0
    for p in range(D.shape[0]):
        ii = rng.integers(0, n, size=(10000, n)); pt += np.percentile(D[p][ii].mean(1), 97.5) < 0
    t = D.mean(1) / (D.std(1, ddof=1) / np.sqrt(n)); Dc = D - D.mean(1, keepdims=True); mins = []
    for _ in range(10000):
        ii = rng.integers(0, n, size=n); X = Dc[:, ii]; mins.append((X.mean(1) / (X.std(1, ddof=1) / np.sqrt(n))).min())
    mins = np.array(mins); padj = np.array([(mins <= tv).mean() for tv in t])
    Dall = zz["diffs"][:, 1:, :].astype(np.float64).reshape(-1, n)
    tall = Dall.mean(1) / (Dall.std(1, ddof=1) / np.sqrt(n)); Dc = Dall - Dall.mean(1, keepdims=True); mins2 = []
    for _ in range(10000):
        ii = rng.integers(0, n, size=n); X = Dc[:, ii]; sd = X.std(1, ddof=1)
        mins2.append(np.where(sd > 0, X.mean(1) / (sd / np.sqrt(n)), 0).min())
    mins2 = np.array(mins2)
    F["gpt2_H_maxt"] = {"pointwise": int(pt), "maxt_35": int((padj < 0.05).sum()), "cells": int(Dall.shape[0]),
                        "maxt_all": int(sum((mins2 <= tv).mean() < 0.05 for tv in tall)),
                        "p_global_all": float((mins2 <= tall.min()).mean())}
    mx = json.load(open(os.path.join(OTD, "runs/e5_maxt/maxt_report.json")))
    F["e5_mc_error"] = math.sqrt(0.0465 * (1 - 0.0465) / 10000)

    # ---------------------------------------------------------------- 8. E6 power and accuracy facts (corr. 4, 21)
    pw = json.load(open(os.path.join(OTD, "review/stats/power_sim_e6a.json")))
    e6 = {}
    for mname, key in (("410m", "D=0.088"), ("1b", "D=0.124")):
        R = pw[f"pythia-{mname}"]["results"][key]
        e6[mname] = {"S1_power": R["S1"]["power_ci"], "S1_sel": R["S1"]["p_sel"],
                     "S1_conf_given_sel": R["S1"]["power_ci"] / R["S1"]["p_sel"], "S2_power": R["S2"]["power_ci"],
                     "thr_points": 100 * R["S1"]["thr_sel"], "A0": pw[f"pythia-{mname}"]["A0_sel"],
                     "Ceff": pw[f"pythia-{mname}"]["Ceff"],
                     "gamma2_points_at_1": 100 * 0.01 * pw[f"pythia-{mname}"]["A0_sel"],
                     "eff_threshold_points": 100 * 0.5 * pw[f"pythia-{mname}"]["Ceff"] * pw[f"pythia-{mname}"]["A0_sel"]}
    kl, rep = [], []
    for mname in ("410m", "1b"):
        dd_ = json.load(open(os.path.join(ROOT, f"otbli/results/task_gate_pythia-{mname}.json")))
        for b in dd_["stage_b"]:
            kl.append(b["records"]["1.0"]["KL"]); rep.append(b["records"]["1.0"]["rep"])
    e6["stageB_gamma1"] = {"KL": [min(kl), max(kl)], "drift": [min(rep), max(rep)], "n": len(kl)}
    nq, nm, accm = {}, {}, {}
    for mname in ("410m", "1b"):
        pb = json.load(open(os.path.join(ROOT, f"otbli/results/results_standard_suite/task_gate_pythia-{mname}.json")))["per_task_baseline"]
        nq[mname] = sum(v["n"] for v in pb.values()); nm[mname] = sum(v["n"] for k, v in pb.items() if k.startswith("mmlu"))
        accm[mname] = sum(v["n"] * v["acc"] for k, v in pb.items() if k.startswith("mmlu")) / nm[mname]
    e6["E6b"] = {"questions": nq, "mmlu": nm, "mmlu_share": nm["1b"] / nq["1b"], "mmlu_base_acc": accm}
    F["e6"] = e6

    # ---------------------------------------------------------------- 9. pools: documents evaluated, boundaries (corr. 10, 11)
    pt_ = json.load(open(os.path.join(OTD, "review/r9/analysis/outputs/pool_tokens_facts.json")))
    F["docs_evaluated_gpt2"] = {x["pool"]: x["documents"] for x in pt_["rows"] if x["tokenizer"] == "gpt2"}
    man = json.load(open(os.path.join(OTD, "pools/manifest.json")))["latest"]
    F["pool_bounds"] = {x["name"]: [x["source_index_start"], x["source_index_end"]] for x in man["pools"]}
    F["pool_min_chars"] = man["min_chars"]

    # ---------------------------------------------------------------- 10. Table 8, random seeds (corr. 15)
    rows = {x["method"]: x for x in csv.DictReader(open(os.path.join(ROOT, "otbli/results/gpt2_baseline_comparison/gpt2_fixed_position_baseline_comparison.csv")))}
    F["random_seeds"] = {k: {"gamma": float(v["selected_gamma"]), "sel": float(v["selection_dL"]), "conf": float(v["confirmation_dL"])}
                         for k, v in rows.items() if k.startswith("random_native_s")}

    # ---------------------------------------------------------------- 11. revisions (TODO-DATA)
    F["revisions"] = {"fineweb_edu": json.load(open(os.path.join(OTD, "pools_r8/manifest.json")))["revision"],
                      "r9_readme": re.findall(r"`([0-9a-f]{40})`", open(os.path.join(OTD, "review/r9/README.md")).read())}

def g(path):
    x = F
    for k in path.split("/"): x = x[k] if not isinstance(x, list) else x[int(k)]
    return x

def check(name, ok_value, *snippets):
    global ok
    T = None
    if TEX:
        t = open(TEX, encoding="utf-8").read()
        t = "\n".join(re.sub(r"(?<!\\)%.*$", "", l) for l in t.split("\n"))
        T = re.sub(r"\s+", " ", t)
    found = all(re.sub(r"\s+", " ", s) in T for s in snippets) if T is not None else None
    good = ok_value and (found is not False)
    ok &= bool(good)
    checks.append((name, bool(ok_value), found))

P = F["prices"]; M1 = F["r1b_mstar_first"]; M2 = F["r1b_mstar_all"]
check("Hoffmann: 0.11--0.16% of L0", r(P["hoffmann_pct_range"][0], 2) == "0.11" and r(P["hoffmann_pct_range"][1], 2) == "0.16",
      "$0.11$--$0.16\\%$ at fixed data")
check("Hoffmann: m = 0.12--0.17", r(P["hoffmann_m_range"][0], 2) == "0.12" and r(P["hoffmann_m_range"][1], 2) == "0.17",
      "by $0.12$--$0.17$ for GPT-2 Large, depending on the pool", "and $m=0.12$--$0.17$")
check("Hoffmann: 3.3--3.8e-3 nats", r(P["hoffmann_dL_nats"][0] * 1e3, 1) == "3.3" and r(P["hoffmann_dL_nats"][1] * 1e3, 1) == "3.8",
      "$3.3$--$3.8\\times10^{-3}$ nats for one block of GPT-2 Large")
check("J four to six times steeper than Kaplan", round(P["steeper_kaplan"][0]) == 4 and round(P["steeper_kaplan"][1]) == 6,
      "four to six times more steeply than the rate of \\citet{kaplan}")
check("J six to twelve times steeper than Hoffmann", round(P["steeper_hoffmann"][0]) == 6 and round(P["steeper_hoffmann"][1]) == 12,
      "six to twelve times more steeply than that of \\citet{chinchilla}")
check("abstract: at least four times", P["steeper_kaplan"][0] >= 4 and P["steeper_hoffmann"][0] >= 4, "least four times more steeply")
check("R1b m* first batch 0.19 [0.08, 0.34], P(below Kaplan) 0.72",
      r(M1["m"], 2) == "0.19" and r(M1["ci"][0], 2) == "0.08" and r(M1["ci"][1], 2) == "0.34" and r(M1["p_below_kaplan"], 2) == "0.72",
      "multiplier is $0.19$ (CI$_{95}$ $[0.08,0.34]$)", "CI$_{95}$ $[0.08,0.34]$ for the out-of-sample cell (R1b, $m^{*}=0.193$)",
      "with bootstrap probability $0.72$")
check("R1b m* all batches 0.13 [0.03, 0.26]", r(M2["m"], 2) == "0.13" and r(M2["ci"][0], 2) == "0.03" and r(M2["ci"][1], 2) == "0.26",
      "it is $0.13$ ($[0.03,0.26]$)")
mp = F["mstar_by_pool"]; kapm = P["kaplan_m"]
hmp = {p: [F["prices_hoff_by_pool"][n][p] for n in ("nonemb", "total")] for p in "ACDE"}
ps = json.load(open(os.path.join(OTD, "review/stats/price_sensitivity.json")))
r1 = {"r1_copy_next_p34_A", "r1_copy_next_p34_D", "r1_copy_next_p34_E"}
others_max = max(x["m_star"] for x in ps["rows"] if x["screen"] not in r1)
check("at either rate only A retained (first batch); between the two rates out of sample; D with all-batch KL at both",
      others_max < min(min(v) for v in hmp.values()) and all(mp[p]["first"] > max(kapm, max(hmp[p])) for p in "A")
      and all(mp[p]["first"] < min(hmp[p]) for p in "DE") and max(hmp["C"]) < mp["C"]["first"] < kapm
      and mp["D"]["all"] > max(kapm, max(hmp["D"])),
      "At either, only \\texttt{copy\\_next} at position~34 on pool~A would be retained", "between the two rates",
      "and pool~D would be retained as well")
check("Table 6: C_eff fully vs base 0.0258", r(P["Ceff_fully_vs_base"], 4) == "0.0258" and r(P["latency_vs_base"] * 100, 2) == "2.68",
      "$\\Ceff=0.75\\times0.0254+0.25\\times0.0268=0.0258$")
R8p, R8h = F["r8_primary"], F["r8_pile"]
check("R8 simultaneous lower bounds -5.2e-4 (-0.022%), Pile -0.027%",
      r(R8p["min_lower_nats"] * 1e4, 1) == "-5.2" and r(R8p["min_lower_pct"], 3) == "-0.022" and r(R8h["min_lower_pct"], 3) == "-0.027"
      and R8p["cells"] == 840 and R8h["cells"] == 750,
      "$-5.2\\times10^{-4}$ nats ($-0.022\\%$; $-0.027\\%$ on Pile text)", "by more than $0.022\\%$ (simultaneous")
C8 = F["r8_counts"]
check("R8 840 = 750 + 15 x 6; six new gates 0.05--0.75",
      C8["primary_gt0"] == 840 and C8["screen"] == 750 and C8["refine"] == 90 and C8["refined_cells"] == 15
      and C8["new_gammas"] == [0.05, 0.075, 0.15, 0.3, 0.4, 0.75],
      "so R8 has $750+15\\times6=840$ cells", "six fixed gates\n($0.05$--$0.75$)")
check("R8 copy: 18% of delta, not material", r(F["r8_copy_oos"]["share_of_delta"] * 100, 0) == "18",
      "and $18\\%$ of\n$\\delta$", "detectable but not\nmaterial")
DG = F["r8_diag"]
check("R8: fused within 3.4e-4 of half; stops at iteration 0; aligned 5e-17--6e-14 at the stops",
      r(DG["max_dev_all"] * 1e4, 1) == "3.4" and DG["stops_at_iteration_0"]
      and sorted(DG["stops"]) == [(0, "gate_proj"), (0, "up_proj"), (5, "down_proj"), (6, "down_proj"), (14, "gate_proj"), (14, "up_proj")]
      and f"{DG['aligned_ratio_at_stops'][0]:.0e}" == "5e-17" and f"{DG['aligned_ratio_at_stops'][1]:.0e}" == "6e-14",
      "$3.4\\times10^{-4}$ of one half of the next block's", "between $5\\times10^{-17}$ and $6\\times10^{-14}$")
K = F["kendall"]
check("Kendall exact one-sided p: 0.978, 0.997, 0.090 (and the figure data)",
      r(K["A"]["p"], 3) == "0.978" and r(K["first_execution"]["p"], 3) == "0.997" and r(K["H"]["p"], 3) == "0.090"
      and abs(K["A"]["csv"] - K["A"]["p"]) < 1e-6 and r(K["A"]["tau"], 3) == "-0.500",
      "exact one-sided $p=0.978$", "exact one-sided $p=0.997$", "$\\tau=-0.667$, $p=0.997$")
DP = F["pythia_D"]
check("Pythia on D: at most 0.0014% (58 and 50 cells)", max(r(v["pct"], 4) for v in DP.values()) == "0.0014"
      and DP["410m"]["cells_neg"] == 58 and DP["1.4b"]["cells_neg"] == 50, "$\\le0.0014^{\\dagger}$", "at most $0.0014\\%$")
PF = F["pythia_full_grid"]
check("529 distinct Pythia cells, all raise the loss at gamma = 1",
      PF["cells_listed"] == 552 and PF["duplicate_410m_final_on_H"] and PF["distinct"] == 529 and PF["all_increase_at_gamma1"],
      "529 distinct", "(checkpoint, pool, position) cells")
H = F["gpt2_H_maxt"]
check("GPT-2 L on H: 16 pointwise, 13 with max-t, 106 of 350 (p_global 0.0004)",
      H["pointwise"] == 16 and H["maxt_35"] == 13 and H["cells"] == 350 and H["maxt_all"] == 106 and r(H["p_global_all"], 4) == "0.0004",
      "(13 after a max-$t$ correction)", "13 remain, and over all 350 cells 106", "($p_{\\mathrm{global}}=0.0004$)")
check("E5: Monte Carlo error of p_global 0.002", r(F["e5_mc_error"], 3) == "0.002", "$p_{\\mathrm{global}}=0.047$: $0.002$")
E = F["e6"]
check("E6 power: 0.998 and 0.989 (S2); S1 split 0.947 x 0.808, 0.887 x 0.729",
      r(E["410m"]["S2_power"], 3) == "0.998" and r(E["1b"]["S2_power"], 3) == "0.989"
      and r(E["410m"]["S1_sel"], 3) == "0.947" and r(E["1b"]["S1_sel"], 3) == "0.887"
      and r(E["410m"]["S1_conf_given_sel"], 3) == "0.808" and r(E["1b"]["S1_conf_given_sel"], 3) == "0.729",
      "$0.989$--$0.998$ otherwise", "probability $0.998$ (410m) and\n$0.989$ (1b)", "(retention $0.947$ and $0.887$, then confirmation $0.808$ and\n$0.729$)")
check("E6 threshold 1.26 (1b), delta (410m); gamma^2 term 0.43--0.48 points",
      r(E["1b"]["thr_points"], 2) == "1.26" and E["410m"]["eff_threshold_points"] < 1.0 and r(E["410m"]["gamma2_points_at_1"], 2) == "0.43"
      and r(E["1b"]["gamma2_points_at_1"], 2) == "0.48" and r(E["1b"]["A0"] * 100, 2) == "47.65" and r(E["1b"]["Ceff"], 4) == "0.0530",
      "$0.5\\times0.0530\\times47.65=1.26$ points", "$0.43$--$0.48$\npoints")
SB = E["stageB_gamma1"]
check("E6a Stage-B candidates at gamma = 1: KL 0.08--0.10, drift 0.11--0.19",
      SB["n"] == 4 and r(SB["KL"][0], 2) == "0.08" and r(SB["KL"][1], 2) == "0.10" and r(SB["drift"][0], 2) == "0.11" and r(SB["drift"][1], 2) == "0.19",
      "(KL\n$0.08$--$0.10$, drift $0.11$--$0.19$)")
EB = E["E6b"]
check("E6b: 9183 of 9783 questions from MMLU (94%), base accuracy 0.23",
      EB["questions"] == {"410m": 9783, "1b": 9783} and EB["mmlu"] == {"410m": 9183, "1b": 9183} and r(100 * EB["mmlu_share"], 0) == "94"
      and all(r(v, 2) == "0.23" for v in EB["mmlu_base_acc"].values()),
      "9183 of the 9783 questions ($94\\%$) are from MMLU", "(accuracy $0.23$)")
DE = F["docs_evaluated_gpt2"]
check("documents behind the evaluated tokens: 176, 88, 177",
      DE["pool_A"] == 176 and DE["D_sel"] == 88 and DE["E_sel"] == 177, "come from 176, 88\nand 177 documents",
      "A & 176 & 3.034", "D & 88 & 2.368", "E & 177 & 2.447")
B = F["pool_bounds"]
check("pool boundaries in the unshuffled stream; 200-character minimum",
      B == {"C_final": [900, 3955], "D_sel": [3955, 5478], "E_sel": [5478, 7007], "G_pile": [7007, 10068]} and F["pool_min_chars"] == 200,
      "$[900,3955)$, $[3955,5478)$, $[5478,7007)$ and\n$[7007,10068)$")
RS = F["random_seeds"]
check("Table 8: seed 2 the only one with d < 0; seeds 1, 3, 4 select 0; seed 0 (gamma 0.5) d = +9e-5",
      RS["random_native_s2"]["conf"] < 0 and all(RS[f"random_native_s{s}"]["gamma"] == 0.0 for s in (1, 3, 4))
      and RS["random_native_s0"]["gamma"] == 0.5 and r(RS["random_native_s0"]["conf"] * 1e5, 0) == "9"
      and RS["random_native_s0"]["sel"] < RS["random_native_s2"]["sel"],
      "\\texttt{random} (seed 2)", "seed~0 ($\\hat\\gamma=0.5$, the best on\nselection) gives $\\overline d=+9\\times10^{-5}$")
RV = F["revisions"]
check("revisions: FineWeb-Edu 87f0914; R9 downloads 32b71b1, fedc38a, 9879c9b",
      RV["fineweb_edu"].startswith("87f0914") and [x[:7] for x in RV["r9_readme"]][:3] == ["32b71b1", "fedc38a", "9879c9b"],
      "FineWeb-Edu \\texttt{87f0914}", "(\\texttt{32b71b1},\n\\texttt{9879c9b}, \\texttt{fedc38a})")

for name, v, found in checks:
    status = "ok" if v and found is not False else "FAIL"
    print(f"{status:4s}  {name}" + ("" if found is None else ("" if found else "   [text not found]")))
print(f"{sum(1 for _, v, f in checks if v and f is not False)} of {len(checks)} checks pass")
if OUT:
    json.dump(F, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("RESULT:", "ALL OK" if ok else "CHECK THE ITEMS ABOVE")
