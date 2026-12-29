#!/usr/bin/env python3
"""Numbers of the paper that no other script of this repository prints, recomputed from the stored files:

  prices            the price of one block against two scaling laws, and the break-even multipliers
  r8                Llama-3.2-1B: grid points, simultaneous lower bounds, the copy out of sample, OT-DUS weights
  gpt2_H            the barycenter of GPT-2 Large on pool H with the correction for the maximum
  pythia            the largest reductions on pools H and D; the loss at full strength on the full grid
  kendall           exact one-sided p-values of the trajectory test
  e6                the threshold of the accuracy rule, its candidates at full strength, the standard suite

usage: python3 -I paper_numbers.py <repository root> [<numbers.json>]

Prints every statement with "ok" if the stored files give it and "FAIL" if not, and writes the recomputed
values if a file name is given. The archives are unpacked into a temporary directory. No model is
evaluated. Needs numpy; takes about ten seconds."""
import csv
import glob
import itertools
import json
import math
import os
import sys
import tarfile
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results"))
from ceff import CEFF  # noqa: E402

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
OTD = os.path.join(ROOT, "ot_depth_runs")
DELTA = 1e-3                                # materiality margin, nats
F = {}                                      # the recomputed values
statements = []


def load(*path):
    with open(os.path.join(*path)) as f:
        return json.load(f)


def table(*path):
    with open(os.path.join(*path)) as f:
        return list(csv.DictReader(f))


def unpack(rel, tmp):
    d = os.path.join(tmp, os.path.basename(rel).split(".")[0])
    os.makedirs(d)
    with tarfile.open(os.path.join(OTD, rel)) as t:
        for m in t.getmembers():
            assert not (m.name.startswith("/") or ".." in m.name.split("/")), m.name
        t.extractall(d, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(d)
    return d


def say(text, holds):
    statements.append((text, bool(holds)))


def is_(x, digits, printed):
    """x rounds to the printed value."""
    return f"{x:.{digits}f}" == printed


def prices():
    """One more block of GPT-2 Large under two scaling laws, in units of the efficiency term of J.

    Kaplan et al. (2020): L ~ N^-0.076, N without the embeddings, so dL/L0 = 0.076/36 for one of 36 blocks.
    Hoffmann et al. (2022): L = E + A N^-0.34 + ..., A = 406.4, so dL = 0.34 A N^-0.34 dN/N at fixed data;
    N with or without the embeddings."""
    d = 1280
    blk = 12 * d * d + 13 * d
    nonemb = 36 * blk + 2 * d
    total = nonemb + 50257 * d + 1024 * d
    c = 0.5 * CEFF["gpt2-large"]            # the efficiency term of J
    L0 = {"C": load(OTD, "runs/r9/r1b_kl/C_r1b.json")["L0"]}
    for p in "ADE":
        L0[p] = load(OTD, f"review/r1/runs/r1_copy_next_p34_{p}/summary.json")["L0_sel"]
    al, A = 0.34, 406.4
    hoff = {}
    for name, N, frac in (("nonemb", nonemb, blk / nonemb), ("total", total, blk / total)):
        dL = al * A * N ** (-al) * frac
        hoff[name] = {"dL": dL, **{p: {"pct": 100 * dL / L0[p], "m": dL / L0[p] / c} for p in L0}}
    pcts = [hoff[n][p]["pct"] for n in hoff for p in L0]
    ms = [hoff[n][p]["m"] for n in hoff for p in L0]
    sens = load(OTD, "review/stats/price_sensitivity.json")
    kaplan = sens["scaling_law_m"]          # the five models of the full-grid screens
    F["prices"] = {"block_params": blk, "nonemb": nonemb, "total": total, "L0": L0, "Ceff": CEFF["gpt2-large"],
                   "hoffmann_dL_nats": [hoff["total"]["dL"], hoff["nonemb"]["dL"]],
                   "hoffmann_pct_range": [min(pcts), max(pcts)], "hoffmann_m_range": [min(ms), max(ms)],
                   "hoffmann_m": {n: {p: hoff[n][p]["m"] for p in L0} for n in hoff},
                   "kaplan_m": kaplan, "steeper_kaplan": [1 / max(kaplan.values()), 1 / min(kaplan.values())],
                   "steeper_hoffmann": [c / (max(pcts) / 100), c / (min(pcts) / 100)]}
    P = F["prices"]
    say("one block of GPT-2 Large under the fit of Hoffmann et al.: 3.3-3.8e-3 nats",
        is_(P["hoffmann_dL_nats"][0] * 1e3, 1, "3.3") and is_(P["hoffmann_dL_nats"][1] * 1e3, 1, "3.8"))
    say("  0.11-0.16 % of L0 on pools A, C, D and E, and m = 0.09-0.13",
        is_(P["hoffmann_pct_range"][0], 2, "0.11") and is_(P["hoffmann_pct_range"][1], 2, "0.16")
        and is_(P["hoffmann_m_range"][0], 2, "0.09") and is_(P["hoffmann_m_range"][1], 2, "0.13"))
    say("J prices compute 5 to 6 times more steeply than Kaplan et al. (five models; m = 0.17-0.20)",
        is_(min(kaplan.values()), 2, "0.17") and is_(max(kaplan.values()), 2, "0.20")
        and is_(P["steeper_kaplan"][0], 0, "5") and is_(P["steeper_kaplan"][1], 0, "6"))
    say("  and 8 to 11.5 times more steeply than Hoffmann et al. (GPT-2 Large)",
        is_(P["steeper_hoffmann"][0], 0, "8") and is_(P["steeper_hoffmann"][1], 1, "11.5"))

    # break-even multipliers: the copy at position 34 on each pool, with KL and drift on the first batch or on all
    kf = load(OTD, "review/r9/analysis/outputs/r1b_kl_facts.json")["facts"]
    copy = {p: {"first": kf[k]["screen"]["break_even_first"], "all": kf[k]["screen"]["break_even_all"]}
            for p, k in (("A", "A_r1"), ("D", "D_r1"), ("E", "E_r1"))}
    others = max(x["m_star"] for x in sens["rows"] if not x["screen"].startswith("r1_copy_next_p34_"))
    late = {}                               # the screens of R10-R13, from their tables
    for f in sorted(glob.glob(os.path.join(OTD, "results/R1[0-3]/*.csv"))):
        best = {}
        for x in table(f):
            if int(x["feasible"]):
                e = 0.5 * float(x["C_eff"])
                best.setdefault(x["position"], []).append(((float(x["J"]) - e) / e, float(x["dL"])))
        late[os.path.basename(f)[:-4]] = max([-min(v)[0] for v in best.values() if min(v)[0] < 0 and min(v)[1] < -DELTA],
                                             default=0.0)
    F["break_even"] = {"copy_next_34": copy, "largest_of_the_other_full_grid_screens": others,
                       "largest_of_R10_to_R13": max(late.values()), "screens_of_R10_to_R13": len(late)}
    laws = {p: [kaplan["gpt2-large"]] + [hoff[n][p]["m"] for n in hoff] for p in "ADE"}
    say("at either price the full-grid screens retain the copy at position 34 on pool A and nothing else",
        copy["A"]["first"] > max(laws["A"]) and all(copy[p]["first"] < min(laws[p]) for p in "DE")
        and others < min(min(v) for v in laws.values()) and max(late.values()) < min(min(v) for v in laws.values()))
    say("  with KL and drift on every batch, on pool D as well",
        all(copy[p]["all"] > max(laws[p]) for p in "AD") and copy["E"]["all"] < min(laws["E"]))
    say("the 31 screens of R10-R13 need more than a 40-fold cut of the price", len(late) == 31 and max(late.values()) < 1 / 40)


def r8():
    """Llama-3.2-1B on FineWeb-Edu (840 grid points with gamma > 0) and on pool H (750)."""
    def cells(arms):
        out = []
        for a in arms:
            d = os.path.join(OTD, "runs/r8", a)
            z = np.load(d + "/screen.npz", allow_pickle=False)
            gam = [float(x) for x in z["gammas"]]
            for pi in range(len(z["positions"])):
                out += [z["diffs"][pi, gi] for gi, g in enumerate(gam) if g > 0]
            if os.path.exists(d + "/refine.npz"):
                z = np.load(d + "/refine.npz", allow_pickle=False)
                for k in [k for k in z.files if k.startswith("diffs_i")]:
                    grid = [float(x) for x in z["rgrid_i" + k.split("_i")[1]]]
                    out += [z[k][j] for j, g in enumerate(grid) if g > 0 and g not in gam]
        return np.array(out, dtype=np.float64), load(d, "summary.json")["L0_sel"]

    rng = np.random.default_rng(0)
    for tag, arms in (("fineweb", ["fwe_sel_otdus/otdus_released", "fwe_sel_otdus/otdus_aligned",
                                   "fwe_sel_ours/barycenter", "fwe_sel_ours/naive", "fwe_sel_ours/copy_next"]),
                      ("H", ["pile_H/otdus_released", "pile_H/otdus_aligned", "pile_H/barycenter", "pile_H/naive",
                             "pile_H/copy_next"])):
        D, L0 = cells(arms)                 # paired differences, [grid points, batches]
        n = D.shape[1]
        mean, se = D.mean(1), D.std(1, ddof=1) / np.sqrt(n)
        centred, largest = D - mean[:, None], np.empty(10000)
        for s in range(0, 10000, 250):      # bootstrap of the largest t over all grid points
            X = centred[:, rng.integers(0, n, size=(250, n))]
            sd = X.std(2, ddof=1) / np.sqrt(n)
            with np.errstate(divide="ignore", invalid="ignore"):
                largest[s:s + 250] = np.where(sd > 0, X.mean(2) / sd, 0.0).max(0)
        lower = mean - np.quantile(largest, 0.95) * se
        F[f"r8_{tag}"] = {"cells": int(D.shape[0]), "min_lower_nats": float(lower.min()),
                          "min_lower_pct": float(100 * lower.min() / L0)}
    a, b = F["r8_fineweb"], F["r8_H"]
    say("Llama-3.2-1B, FineWeb-Edu: simultaneous 95 % lower bounds above -5.2e-4 nats (-0.022 % of L0)",
        is_(a["min_lower_nats"] * 1e4, 1, "-5.2") and is_(a["min_lower_pct"], 3, "-0.022"))
    say("  pool H: above -0.027 % of L0", is_(b["min_lower_pct"], 3, "-0.027") and b["cells"] == 750)

    rows = [x for x in table(OTD, "review/r8/results/r8_cells.csv") if x["pool"] == "primary" and float(x["gamma"]) > 0]
    fine = [x for x in rows if x["source"] == "refine"]
    F["r8_counts"] = {"primary_gt0": len(rows), "screen": sum(x["source"] == "screen" for x in rows),
                      "refine": len(fine), "refined_cells": len({(x["arm"], x["i"]) for x in fine}),
                      "new_gammas": sorted({float(x["gamma"]) for x in fine})}
    c = F["r8_counts"]
    say("  750 + 15 x 6 = 840 grid points", a["cells"] == c["primary_gt0"] == 840 and c["screen"] == 750
        and c["refined_cells"] == 15 and c["refine"] == 90 and len(c["new_gammas"]) == 6)

    oos = load(OTD, "runs/r8/fwe_conf/oos.json")
    x = oos["arms"]["copy_next"]["lossonly"]
    F["r8_copy_oos"] = {"d": x["dL_conf"], "share_of_delta": abs(x["dL_conf"]) / DELTA,
                        "ci_pct": [100 * y / oos["L0_conf"] for y in x["ci"]]}
    say("  the copy out of sample: 18 % of delta", is_(100 * F["r8_copy_oos"]["share_of_delta"], 0, "18"))

    # The fused projections of the released OT-DUS arm: ||W - W2/2|| / ||W2/2|| = ||aligned W1|| / ||W2||.
    # From ||W||/||W2|| and the cosine by the law of cosines; for the gate and up projections, where this is at
    # machine precision, from ||aligned W1|| / ||W1||.
    diag = load(OTD, "runs/r8/fwe_sel_otdus/otdus_diagnostics.json")
    dev = {}
    for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
              "mlp.up_proj", "mlp.down_proj"):
        best = 0.0
        for p in diag:
            v = diag[p]["released"][k + ".weight"]
            if k in ("mlp.gate_proj", "mlp.up_proj"):
                best = max(best, v["aligned_over_prev_norm"])
            else:
                q, cos = v["fused_over_next_norm"], v["cos_aligned_next"]
                best = max(best, -cos + math.sqrt(max(cos * cos - 1 + 4 * q * q, 0.0)))
        dev[k.split(".")[1]] = best
    stops = sorted({(k.split("|")[0].split(".")[1], int(p)) for p in diag for k, v in diag[p]["plans"].items()
                    if v.get("numerical_error_break")})
    F["r8_otdus"] = {"distance_from_half_of_next": dev, "largest": max(dev.values()), "solver_stops": stops,
                     "stops_at_first_iteration": all(v["niter"] == 0 for p in diag for v in diag[p]["plans"].values()
                                                     if v.get("numerical_error_break"))}
    x = F["r8_otdus"]
    say("  the fused projections of OT-DUS are within 7e-4 of half the next block's, in relative norm",
        is_(x["largest"] * 1e4, 0, "7"))
    say("  the solver stops at its first iteration for gate and up at positions 0 and 14, for down at 5 and 6",
        x["stops_at_first_iteration"] and stops == [("down_proj", 5), ("down_proj", 6), ("gate_proj", 0),
                                                    ("gate_proj", 14), ("up_proj", 0), ("up_proj", 14)])


def gpt2_H(R4B):
    """GPT-2 Large, barycenter, pool H: intervals of each position and the correction for the largest effect."""
    z = np.load(os.path.join(R4B, "runs/r4b_gpt2_bary_H/screen.npz"), allow_pickle=False)
    gam = [float(x) for x in z["gammas"]]
    D = z["diffs"][:, gam.index(0.1), :].astype(np.float64)
    rng = np.random.default_rng(0)
    n = D.shape[1]
    single = sum(np.percentile(D[p][rng.integers(0, n, size=(10000, n))].mean(1), 97.5) < 0 for p in range(D.shape[0]))

    def t_and_minima(X):
        t = X.mean(1) / (X.std(1, ddof=1) / np.sqrt(n))
        centred, low = X - X.mean(1, keepdims=True), []
        for _ in range(10000):
            Y = centred[:, rng.integers(0, n, size=n)]
            sd = Y.std(1, ddof=1)
            low.append(np.where(sd > 0, Y.mean(1) / (sd / np.sqrt(n)), 0).min())
        return t, np.array(low)

    t, low = t_and_minima(D)
    every = z["diffs"][:, 1:, :].astype(np.float64).reshape(-1, n)
    t_all, low_all = t_and_minima(every)
    F["gpt2_H"] = {"positions_alone": int(single), "positions_after_correction": int(sum((low <= x).mean() < 0.05 for x in t)),
                   "grid_points": int(every.shape[0]),
                   "grid_points_after_correction": int(sum((low_all <= x).mean() < 0.05 for x in t_all)),
                   "p_global": float((low_all <= t_all.min()).mean())}
    x = F["gpt2_H"]
    say("GPT-2 Large on H at gamma = 0.1: 16 of 35 positions alone, 13 after the correction for the maximum",
        D.shape[0] == 35 and x["positions_alone"] == 16 and x["positions_after_correction"] == 13)
    say("  over all 350 grid points 106 (p_global 0.0004)", x["grid_points"] == 350
        and x["grid_points_after_correction"] == 106 and is_(x["p_global"], 4, "0.0004"))
    p = load(OTD, "runs/e5_maxt/maxt_report.json")["maxt"][0]["p_global"]
    F["e5_p_global_error"] = math.sqrt(p * (1 - p) / 10000)
    say("  on pool A, p_global = 0.0465 has a standard error of 0.002 (10,000 resamples)",
        p == 0.0465 and is_(F["e5_p_global_error"], 3, "0.002"))


def pythia(R345, R4B):
    """The largest reduction among the grid points within the bounds, and the loss at gamma = 1 on the full grid."""
    sizes = ("410m", "1b", "1.4b", "2.8b")
    runs = {"H": [os.path.join(R345, f"runs/r4_e2_pythia-{m}") for m in sizes],
            "D": [os.path.join(R4B, f"runs/r4b_e2_pythia-{m}_D") for m in ("410m", "1.4b")]}
    F["pythia_largest_reduction_pct"] = {}
    for pool, dirs in runs.items():
        for d in dirs:
            z = np.load(d + "/screen.npz", allow_pickle=False)
            mean = z["diffs"].astype(np.float64).mean(-1)
            m = mean[z["feasible"].astype(bool) & (z["gammas"][None, :] > 0)].min()
            name = os.path.basename(d).split("pythia-")[1].split("_")[0]
            F["pythia_largest_reduction_pct"][f"{name} {pool}"] = float(-100 * m / load(d, "summary.json")["L0_sel"])
    x = F["pythia_largest_reduction_pct"]
    say("Pythia: the largest reduction within the bounds is 0.002 % of L0 on H and 0.0014 % on D",
        is_(max(v for k, v in x.items() if k.endswith("H")), 3, "0.002")
        and is_(max(v for k, v in x.items() if k.endswith("D")), 4, "0.0014"))

    def full(path):
        z = np.load(path + "/screen.npz", allow_pickle=False)
        last = z["diffs"][:, [float(g) for g in z["gammas"]].index(1.0), :].mean(-1)
        return z["diffs"].shape[0], bool((last > 0).all())
    dirs = [d for pat in ("r3_prereg410m_step*", "r4_e2_pythia-*", "r4_prereg410m_step*")
            for d in sorted(glob.glob(os.path.join(R345, "runs", pat)))] + runs["D"]
    r = [full(d) for d in dirs]
    a, b = (np.load(os.path.join(R345, "runs", d, "screen.npz"))["diffs"]
            for d in ("r4_e2_pythia-410m", "r4_prereg410m_step143000"))
    same = bool(np.array_equal(a, b))       # the final checkpoint of 410m on H was run twice
    F["pythia_full_strength"] = {"cells_run": sum(n for n, _ in r), "final_410m_on_H_run_twice": same,
                                 "distinct": sum(n for n, _ in r) - (a.shape[0] if same else 0),
                                 "all_raise_the_loss": all(up for _, up in r)}
    x = F["pythia_full_strength"]
    say("  at gamma = 1 all 529 distinct (checkpoint, pool, position) cells of the full grid raise the loss",
        x["distinct"] == 529 and x["all_raise_the_loss"])


def kendall():
    """P(tau >= the observed one) over the 9! orders of nine checkpoints."""
    n = 9
    pairs = n * (n - 1) // 2
    S = np.array([sum(1 if perm[j] > perm[i] else -1 for i in range(n) for j in range(i + 1, n))
                  for perm in itertools.permutations(range(n))])
    rows = table(OTD, "figures/data/trajectory.csv")
    F["kendall"] = {}
    for pool in ("A", "H"):
        r = [x for x in rows if x["pool"] == pool and x["run"] != "kendall"]
        step, g = [float(x["step"]) for x in r], [float(x["ghat"]) for x in r]
        s = int(sum(np.sign((step[j] - step[i]) * (g[j] - g[i])) for i in range(n) for j in range(i + 1, n)))
        F["kendall"][pool] = {"tau": s / pairs, "p": float((S >= s).mean())}
    F["kendall"]["A, selection at gamma = 0.1"] = {"tau": -24 / pairs, "p": float((S >= -24).mean())}
    k = F["kendall"]
    say("trajectory test, exact one-sided p: 0.978 on pool A (tau = -0.500), 0.090 on H (+0.389)",
        is_(k["A"]["p"], 3, "0.978") and is_(k["A"]["tau"], 3, "-0.500")
        and is_(k["H"]["p"], 3, "0.090") and is_(k["H"]["tau"], 3, "0.389"))
    say("  and 0.997 with the selection at gamma = 0.1 (tau = -0.667)",
        is_(k["A, selection at gamma = 0.1"]["p"], 3, "0.997"))


def e6():
    """Accuracy as the target: the terms of the rule in points, and the make-up of the standard suite."""
    P = load(OTD, "review/stats/power_exact_e6a.json")
    F["e6"] = {}
    kl, rep = [], []
    for m in ("410m", "1b"):
        A0, ce = P[f"pythia-{m}"]["A0_sel"], P[f"pythia-{m}"]["Ceff"]
        F["e6"][m] = {"A0": A0, "C_eff": ce, "efficiency_term_points": 100 * 0.5 * ce * A0,
                      "gamma2_term_points_at_1": 100 * 0.01 * A0}
        for b in load(ROOT, f"otbli/results/task_gate_pythia-{m}.json")["stage_b"]:
            kl.append(b["records"]["1.0"]["KL"])
            rep.append(b["records"]["1.0"]["rep"])
        t = load(ROOT, f"otbli/results/results_standard_suite/task_gate_pythia-{m}.json")["per_task_baseline"]
        mmlu = [v for k, v in t.items() if k.startswith("mmlu")]
        F["e6"][m].update(standard_suite=sum(v["n"] for v in t.values()), mmlu=sum(v["n"] for v in mmlu),
                          mmlu_accuracy=sum(v["n"] * v["acc"] for v in mmlu) / sum(v["n"] for v in mmlu))
    F["e6"]["stage_b_at_gamma_1"] = {"candidates": len(kl), "KL": [min(kl), max(kl)], "drift": [min(rep), max(rep)]}
    a, b, s = F["e6"]["410m"], F["e6"]["1b"], F["e6"]["stage_b_at_gamma_1"]
    say("E6, threshold of the selection: 0.5 x 0.0530 x 47.65 = 1.26 points for 1b, the margin of 1 point for 410m",
        is_(b["C_eff"], 4, "0.0530") and is_(100 * b["A0"], 2, "47.65") and is_(b["efficiency_term_points"], 2, "1.26")
        and a["efficiency_term_points"] < 1)
    say("  the gamma^2 term would add 0.43-0.48 points at gamma = 1",
        is_(a["gamma2_term_points_at_1"], 2, "0.43") and is_(b["gamma2_term_points_at_1"], 2, "0.48"))
    say("  at gamma = 1 the four Stage-B candidates have KL 0.08-0.10 and drift 0.11-0.19",
        s["candidates"] == 4 and is_(s["KL"][0], 2, "0.08") and is_(s["KL"][1], 2, "0.10")
        and is_(s["drift"][0], 2, "0.11") and is_(s["drift"][1], 2, "0.19"))
    say("  standard suite: 9183 of 9783 questions (94 %) from MMLU, accuracy 0.23 there",
        all(x["standard_suite"] == 9783 and x["mmlu"] == 9183 and is_(100 * x["mmlu"] / x["standard_suite"], 0, "94")
            and is_(x["mmlu_accuracy"], 2, "0.23") for x in (a, b)))


with tempfile.TemporaryDirectory() as tmp:
    R345 = unpack("review/r345/r345_results.tgz", tmp)
    R4B = unpack("review/r4b_r1b/r4b_r1b_results.tgz", tmp)
    prices()
    r8()
    gpt2_H(R4B)
    pythia(R345, R4B)
    kendall()
    e6()

for text, holds in statements:
    print(f"{'ok' if holds else 'FAIL':4s}  {text}")
good = sum(h for _, h in statements)
print(f"{good} of {len(statements)} statements hold")
if OUT:
    with open(OUT, "w") as f:
        json.dump(F, f, indent=1)
        f.write("\n")
sys.exit(good != len(statements))
