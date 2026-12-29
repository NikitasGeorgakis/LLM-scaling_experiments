#!/usr/bin/env python3
"""Numbers of the paper, most of which no other script of this repository prints, recomputed from the stored files:

  prices            the price of one block against two scaling laws, and the break-even multipliers
  closest           the grid point that comes closest to the price: standard error of its loss change
  repeats           the full-grid screens that repeat another one, and the counts without them
  costs             C_eff relative to the base model, and the C_eff that the screens recorded
  documents         the documents at the boundaries of the blocks of batches on two confirmation pools
  r8                Llama-3.2-1B: grid points, the copy out of sample, OT-DUS weights
  r5                GPT-2 Large at position 11: the interval of the largest reduction of the copy
  pythia            the largest reductions on pools H and D; the loss at full strength on the full grid
  profiles          the barycenter position by position on pools A, D, E and H, and the base losses
  pool_a            pool A: the batches behind the reductions of Pythia, and the two pipelines on the same text
  kendall           exact one-sided p-values of the trajectory test
  e6                the threshold of the accuracy rule, its candidates at full strength, the standard suite

usage: python3 -I paper_numbers.py <repository root> [<numbers.json>]

Prints every statement with "ok" if the stored files give it and "FAIL" if not, and writes the recomputed
values if a file name is given. The archives are unpacked into a temporary directory. No model is
evaluated. Needs numpy; takes a few seconds."""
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
from ceff import CEFF, ROWS, of  # noqa: E402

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


def screen(path):
    """Loss changes [position, gate, batch] of a screen, its positions and its gates."""
    z = np.load(path + "/screen.npz", allow_pickle=False)
    return (z["diffs"].astype(np.float64), [int(p) for p in z["positions"]],
            [round(float(g), 9) for g in z["gammas"]])


def interval(v):
    """95 % bootstrap interval of the mean over the batches: 10,000 resamples, seed 0."""
    i = np.random.default_rng(0).integers(0, len(v), size=(10000, len(v)))
    return [float(e) for e in np.percentile(v[i].mean(-1), [2.5, 97.5])]


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def spearman(a, b):
    assert len(set(a)) == len(a) and len(set(b)) == len(b)      # no ties
    return pearson(a.argsort().argsort(), b.argsort().argsort())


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


def closest():
    """The copy at position 34 of GPT-2 Large on pool A at gamma = 0.75, in units of L0, as J counts the loss.

    R1 did not store the per-batch losses of its refinement gates. R9, item 3 evaluated the same 25 batches at
    every gate of R1; at the gates that R1 did store the two are equal."""
    z = np.load(os.path.join(OTD, "runs/r9/r1b_kl/A_r1_per_batch.npz"), allow_pickle=False)
    s = np.load(os.path.join(OTD, "review/r1/runs/r1_copy_next_p34_A/screen.npz"), allow_pickle=False)
    d = z["loss"] - z["base"][None, :]
    gam, stored = [float(g) for g in z["gammas"]], [float(g) for g in s["gammas"]]
    equal = all(np.array_equal(d[gam.index(g)], s["diffs"][0, k]) for k, g in enumerate(stored) if g > 0)
    i, L0, n = gam.index(0.75), float(z["base"].mean()), d.shape[1]
    se = float(d[i].std(ddof=1) / math.sqrt(n)) / L0
    first = 2 * float(z["kl"][i, 0]) + float(z["rep"][i, 0])
    every = 2 * float(z["kl"][i].mean()) + float(z["rep"][i].mean())
    F["closest"] = {"dL_over_L0": float(d[i].mean()) / L0, "se_over_L0": se, "batches": n, "equal_to_R1": equal,
                    "KL_and_drift_terms": {"first_batch": first, "every_batch": every},
                    "in_standard_errors": {"first_batch": first / se, "every_batch": every / se}}
    x = F["closest"]
    say("the copy on pool A at gamma = 0.75: loss change -1.80 % of L0, standard error 1.0 % (25 batches)",
        equal and n == 25 and is_(100 * x["dL_over_L0"], 2, "-1.80") and is_(100 * se, 1, "1.0"))
    say("  2 KL + D_rep is about seven standard errors, and larger with every batch",
        is_(x["in_standard_errors"]["first_batch"], 0, "7") and every > first)


def repeats():
    """A full-grid screen repeats another one if all its cells (weights, construction, pool, position) are in it.
    `main` and step143000 of Pythia-410m are the same weights."""
    S = [x for x in table(OTD, "results/summary.csv") if x["experiment"] in ("R1", "R2", "R3", "R4", "R4b")]
    screen, short = {}, {}
    for x in S:
        last = (x["model"], x["revision"]) == ("pythia-410m", "main")
        key = (x["model"], "step143000" if last else x["revision"], x["construction"], x["pool"])
        rows = table(OTD, "results", x["experiment"], x["screen"] + ".csv")
        screen[x["screen"]] = {(key, p["position"], p["gamma"]): p for p in rows}
        short[x["screen"]] = float(x["min_shortfall"] or "inf")
    cells = {a: {k[:2] for k in pts} for a, pts in screen.items()}
    inside = {}
    for a in screen:
        for b in screen:
            if a != b and cells[a] <= cells[b] and (cells[a] != cells[b] or a > b):
                inside.setdefault(a, b)
    equal = all(screen[a][k][c] == screen[b][k][c] for a, b in inside.items() for k in set(screen[a]) & set(screen[b])
                for c in ("dL", "KL", "D_rep"))

    def kept(pts):                          # a gate without the efficiency term of J
        best = {}
        for (_, pos, _), p in pts.items():
            if int(p["feasible"]) and float(p["gamma"]) > 0:
                best.setdefault(pos, []).append((float(p["J"]) - 0.5 * float(p["C_eff"]), float(p["dL"])))
        return any(min(v)[0] < 0 and min(v)[1] < -DELTA for v in best.values())

    rest = [a for a in screen if a not in inside]
    F["repeats"] = {"screens": len(screen), "inside_another_screen": inside, "equal_at_the_shared_grid_points": equal}
    for name, group in (("all", list(screen)), ("without_repeats", rest)):
        F["repeats"][name] = {"screens": len(group), "median_shortfall": float(np.median([short[a] for a in group])),
                              "above_50": sum(short[a] > 50 for a in group),
                              "kept_without_the_price": sum(kept(screen[a]) for a in group)}
    x, y, z = F["repeats"], F["repeats"]["all"], F["repeats"]["without_repeats"]
    kind = [(*next(iter(cells[a]))[0][::3], len(cells[a])) for a in inside]     # (model, pool, number of positions)
    say("11 of the 56 full-grid screens repeat cells of another, with the same values at the shared grid points",
        x["screens"] == 56 and len(inside) == 11 and equal
        and kind.count(("pythia-410m", "pool_A", 3)) == 10 and kind.count(("pythia-410m", "H_sel", 23)) == 1)
    say("  all 56: median shortfall 29x, 20 above 50x, 13 keep a gate when the price is removed",
        is_(y["median_shortfall"], 0, "29") and y["above_50"] == 20 and y["kept_without_the_price"] == 13)
    say("  without the repeats: median 32x, 17 of 45 above 50x, 12 of 45 keep a gate",
        is_(z["median_shortfall"], 0, "32") and (z["screens"], z["above_50"], z["kept_without_the_price"]) == (45, 17, 12))


def costs(full, others):
    """Two other values of C_eff: with the increases over the base model, and the one that the screens recorded
    while they ran, whose latency term measures only timing noise."""
    larger = [(0.75 * r["param_share"] / (1 - r["param_share"]) + 0.25 * r["latency"]) / r["C_eff"] - 1
              for r in ROWS.values()]

    def points(path):                       # (position, gamma) -> record, refinement included
        s, out = load(path), {}
        if "model_key" in s:                # R5: one position
            out = {("", float(g)): r for g, r in s["records"].items() if float(g) > 0}
            return s["model_key"], s["records"]["0.0"]["loss"], out
        blocks = list(s["records"].items()) + [(str((s.get("refined") or {}).get("i")), s.get("refine_records") or {})]
        blocks += [(i, b["records"]) for i, b in (s.get("refine") or {}).items()]
        for i, gates in blocks:
            for g, r in gates.items():
                if float(g) > 0:
                    out.setdefault((i, round(float(g), 6)), r)
        return s["model"], s["L0_sel"], out

    n, above, kept, over, ratio = 0, 0, 0, [], []
    for path in full + others:
        model, L0, recs = points(path)
        C = of(model)
        n += len(recs)
        above += sum(r["Ceff"] > C for r in recs.values())
        if path not in full:
            continue
        need = {C: [], "recorded": []}
        for (i, g), r in recs.items():
            gain, rest = -r["dL_raw"] / L0, 2 * r["KL"] + r["rep"] + 0.01 * g * g
            if gain > 0.5 * r["Ceff"] + 0.01 * g * g:
                over.append(f"{os.path.basename(os.path.dirname(path))} {i} {g:g}")
            if gain > 0 and r["KL"] <= 0.05 and r["rep"] <= 0.05:
                need[C].append((0.5 * C + rest) / gain)
                need["recorded"].append((0.5 * r["Ceff"] + rest) / gain)
                kept += gain > 0.5 * r["Ceff"] + rest
        ratio.append(min(need["recorded"]) / min(need[C]))
    F["costs"] = {"relative_to_the_base_model": [min(larger), max(larger)], "grid_points": n,
                  "recorded_above_ceff_csv": above, "full_grid_screens": len(ratio),
                  "shortfall_recorded_over_ceff_csv": [min(ratio), max(ratio)],
                  "kept_with_the_recorded": int(kept), "above_the_bound_with_the_recorded": sorted(over)}
    x = F["costs"]
    say("C_eff relative to the base model instead of the expanded one: 2-4 % larger",
        is_(100 * min(larger), 0, "2") and is_(100 * max(larger), 0, "4"))
    say("the C_eff that the screens recorded is below that of ceff.csv at all but six grid points", above == 6)
    say("  with it the shortfalls of the 56 full-grid screens are 15-29 % smaller, and no gate is kept",
        len(ratio) == 56 and is_(100 * (1 - max(ratio)), 0, "15") and is_(100 * (1 - min(ratio)), 0, "29") and kept == 0)
    say("  the loss reduction exceeds the price and the charge on the gate at five grid points, all of the copy at 34",
        x["above_the_bound_with_the_recorded"] == ["r1_copy_next_p34_A 34 0.5", "r1_copy_next_p34_A 34 0.75",
                                                   "r1_copy_next_p34_A 34 1", "r1_copy_next_p34_D 34 0.4",
                                                   "r1_copy_next_p34_D 34 0.5"])


def documents():
    """The evaluated part of two confirmation pools, cut into blocks of four consecutive batches."""
    T = {(t["pool"], t["tokenizer"]): t for t in load(OTD, "runs/r9/pool_tokens/pool_tokens.json")["results"]}
    C, L = T["C_final", "gpt2"], T["L_conf", "llama"]
    longest = {t["pool"]: max(d["tokens"] for d in t["top_documents"]) for t in (C, L)}
    crossed = all(set(dict(t["batches"][k - 1]["doc_tokens"])) & set(dict(t["batches"][k]["doc_tokens"]))
                  for t in (C, L) for k in range(4, 40, 4))
    F["documents"] = {"longest_document_tokens": longest, "tokens_of_a_block": 4 * 8192,
                      "a_document_crosses_every_boundary": crossed}
    say("pools C and L_conf, evaluated part: a block of four batches is longer than any document",
        max(longest.values()) < 4 * 8192)
    say("  and a document crosses every boundary between two blocks", crossed)


def r8():
    """Llama-3.2-1B on FineWeb-Edu."""
    rows = [x for x in table(OTD, "review/r8/results/r8_cells.csv") if x["pool"] == "primary" and float(x["gamma"]) > 0]
    fine = [x for x in rows if x["source"] == "refine"]
    F["r8_counts"] = {"primary_gt0": len(rows), "screen": sum(x["source"] == "screen" for x in rows),
                      "refine": len(fine), "refined_cells": len({(x["arm"], x["i"]) for x in fine}),
                      "new_gammas": sorted({float(x["gamma"]) for x in fine})}
    c = F["r8_counts"]
    say("Llama-3.2-1B on FineWeb-Edu: 750 + 15 x 6 = 840 grid points", c["primary_gt0"] == 840 and c["screen"] == 750
        and c["refined_cells"] == 15 and c["refine"] == 90 and len(c["new_gammas"]) == 6)

    oos = load(OTD, "runs/r8/fwe_conf/oos.json")
    x = oos["arms"]["copy_next"]["lossonly"]
    F["r8_copy_oos"] = {"d": x["dL_conf"], "share_of_delta": abs(x["dL_conf"]) / DELTA,
                        "ci_pct": [100 * y / oos["L0_conf"] for y in x["ci"]]}
    say("  the copy out of sample: 18 % of delta", is_(100 * F["r8_copy_oos"]["share_of_delta"], 0, "18"))

    # The fused projections of the two OT-DUS arms: ||W - W2/2|| / ||W2/2|| = ||aligned W1|| / ||W2||.
    # From ||W||/||W2|| and the cosine by the law of cosines; for the gate and up projections of the released arm,
    # where this is at machine precision, from ||aligned W1|| / ||W1||.
    diag = load(OTD, "runs/r8/fwe_sel_otdus/otdus_diagnostics.json")
    dev, aligned = {}, {}
    for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
              "mlp.up_proj", "mlp.down_proj"):
        name, dist = k.split(".")[1], {"released": [], "aligned": []}
        for arm in dist:
            for p in diag:
                v = diag[p][arm][k + ".weight"]
                q, cos = v["fused_over_next_norm"], v["cos_aligned_next"]
                dist[arm].append(v["aligned_over_prev_norm"] if arm == "released" and k in ("mlp.gate_proj", "mlp.up_proj")
                                 else -cos + math.sqrt(max(cos * cos - 1 + 4 * q * q, 0.0)))
        dev[name] = max(dist["released"])
        aligned[name] = {"median": float(np.median(dist["aligned"])), "largest": max(dist["aligned"])}
    stops = sorted({(k.split("|")[0].split(".")[1], int(p)) for p in diag for k, v in diag[p]["plans"].items()
                    if v.get("numerical_error_break")})
    F["r8_otdus"] = {"distance_from_half_of_next": dev, "largest": max(dev.values()), "aligned": aligned,
                     "solver_stops": stops,
                     "stops_at_first_iteration": all(v["niter"] == 0 for p in diag for v in diag[p]["plans"].values()
                                                     if v.get("numerical_error_break"))}
    x = F["r8_otdus"]
    say("  the fused projections of OT-DUS are within 7e-4 of half the next block's, in relative norm",
        is_(x["largest"] * 1e4, 0, "7"))
    say("  in the aligned arm the median distance is 0.15 (queries), 0.22 (keys), at most 0.05 (others); largest 0.36",
        is_(aligned["q_proj"]["median"], 2, "0.15") and is_(aligned["k_proj"]["median"], 2, "0.22")
        and all(v["median"] <= 0.05 for k, v in aligned.items() if k not in ("q_proj", "k_proj"))
        and is_(max(v["largest"] for v in aligned.values()), 2, "0.36"))
    say("  the solver stops at its first iteration for gate and up at positions 0 and 14, for down at 5 and 6",
        x["stops_at_first_iteration"] and stops == [("down_proj", 5), ("down_proj", 6), ("gate_proj", 0),
                                                    ("gate_proj", 14), ("up_proj", 0), ("up_proj", 14)])


def r5(R345):
    """copy_next at position 11 of GPT-2 Large, pool A, at the gate with the lowest loss."""
    s = load(R345, "runs/r5_locked_gpt2/records_copy_next.json")
    d = np.load(R345 + "/runs/r5_locked_gpt2/diffs_copy_next.npy", allow_pickle=False).astype(np.float64)
    L0, k = s["records"]["0.0"]["loss"], int(d.mean(-1).argmin())
    F["r5_copy_next"] = {"position": s["i"], "gamma": s["grid"][k], "dL_pct": 100 * float(d[k].mean()) / L0,
                         "ci_pct": [100 * e / L0 for e in interval(d[k])]}
    x = F["r5_copy_next"]
    say("the copy at position 11 of GPT-2 Large, pool A: lowest loss at gamma = 0.5, interval [-0.60, -0.13] % of L0",
        x["position"] == 11 and x["gamma"] == 0.5
        and is_(x["ci_pct"][0], 2, "-0.60") and is_(x["ci_pct"][1], 2, "-0.13"))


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

    median = {}
    for m, path in zip(sizes, runs["H"]):
        d, _, gates = screen(path)
        median[m] = 100 * float(np.median(d[:, gates.index(1.0)].mean(-1))) / load(path, "summary.json")["L0_sel"]
    F["pythia_full_strength"]["median_pct_on_H"] = median
    say("  their median on H, final checkpoints: +2.2 % to +5.0 % of L0 per model",
        is_(min(median.values()), 1, "2.2") and is_(max(median.values()), 1, "5.0"))


def profiles(R345, R4B):
    """The barycenter position by position. gamma = 0.1 unless stated."""
    path = {("gpt2-large", p): f"{OTD}/runs/e5_pool{p}" for p in "ADE"}
    path["gpt2-large", "H"] = R4B + "/runs/r4b_gpt2_bary_H"
    for m in ("410m", "1.4b"):
        path.update({(m, "A"): f"{OTD}/runs/e2_pythia-{m}", (m, "D"): f"{R4B}/runs/r4b_e2_pythia-{m}_D",
                     (m, "H"): f"{R345}/runs/r4_e2_pythia-{m}"})
    S = {k: screen(p) for k, p in path.items()}
    at = {k: d[:, gates.index(0.1)] for k, (d, _, gates) in S.items()}      # [position, batch]

    x = np.array([[at["gpt2-large", p][S["gpt2-large", p][1].index(i)] for i in (11, 16, 17, 18)] for p in "ADEH"])
    mean = x.mean(-1)
    t = mean / (x.std(-1, ddof=1) / math.sqrt(x.shape[-1]))
    F["gpt2_four_positions"] = {"dL": [float(mean.max()), float(mean.min())], "t": [float(t.max()), float(t.min())]}
    say("GPT-2 Large at positions 11, 16, 17 and 18 on pools A, D, E and H: -1.3 to -3.3e-3 nats, t from -2.2 to -8.6",
        is_(1e3 * mean.max(), 1, "-1.3") and is_(1e3 * mean.min(), 1, "-3.3")
        and is_(t.max(), 1, "-2.2") and is_(t.min(), 1, "-8.6"))

    L0 = {k: load(p, "summary.json")["L0_sel"] for k, p in path.items()}
    more = {m: L0[m, "H"] - L0[m, "D"] for m in ("gpt2-large", "410m", "1.4b")}
    F["L0_on_H_minus_D"] = more
    say("the base loss is higher on H than on D: by 0.50 nats for GPT-2 Large, 0.39 for Pythia-410m, 0.34 for -1.4b",
        is_(more["gpt2-large"], 2, "0.50") and is_(more["1.4b"], 2, "0.34") and is_(more["410m"], 2, "0.39"))

    rho = {m: {a + b: spearman(at[m, a].mean(-1), at[m, b].mean(-1)) for a, b in ("DH", "AD", "AH")}
           for m in ("410m", "1.4b")}
    F["pythia_spearman"] = rho
    with_a = [rho[m][k] for m in rho for k in ("AD", "AH")]
    say("Pythia, Spearman correlation over the positions, D with H: 0.83 for 410m and 0.72 for 1.4b",
        is_(rho["410m"]["DH"], 2, "0.83") and is_(rho["1.4b"]["DH"], 2, "0.72"))
    say("  A with D or H: 0.19 to 0.45, at most 0.32 for 1.4b",
        is_(min(with_a), 2, "0.19") and is_(max(with_a), 2, "0.45")
        and is_(max(rho["1.4b"]["AD"], rho["1.4b"]["AH"]), 2, "0.32"))

    slope = {}                              # of dL(gamma) through the origin over 0 < gamma <= 0.01, batch by batch
    for p in "ADH":
        d, pos, gates = S["410m", p]
        small = [k for k, g in enumerate(gates) if 0 < g <= 0.01]
        g = np.array([gates[k] for k in small])
        v = (g[:, None] * d[pos.index(5)][small]).sum(0) / (g * g).sum()
        slope[p] = {"mean": float(v.mean()), "ci": interval(v)}
    F["pythia_410m_slope_at_5"] = slope
    say("  slope at position 5 of 410m: -0.028 on A, +0.0028 on D with interval [+0.0003, +0.0055],",
        is_(slope["A"]["mean"], 3, "-0.028") and is_(slope["D"]["mean"], 4, "0.0028")
        and is_(slope["D"]["ci"][0], 4, "0.0003") and is_(slope["D"]["ci"][1], 4, "0.0055"))
    say("    +0.0017 on H, where the interval includes zero",
        is_(slope["H"]["mean"], 4, "0.0017") and slope["H"]["ci"][0] < 0 < slope["H"]["ci"][1])


def pool_a(R345, R4B):
    """Pool A: the batches behind the reductions of Pythia, and the reference pipeline on the same 176 documents."""
    # The best cell of each small-gate screen on pool A: its mean loss change, and in how many batches the loss falls.
    # Batches 0-21 hold only blocks, 22 blocks and whole documents, 23 and 24 whole documents. Then the cell on D and H.
    printed = {
        "410m": (5, "0-21: -1.87 (19/22), 22: +0.00 (0/1), 23-24: +0.74 (0/2), D: +1.16 (2/25), H: +1.16 (1/25)"),
        "1b": (2, "0-21: -2.96 (22/22), 22: -0.73 (1/1), 23-24: +0.46 (0/2), H: +0.82 (2/25)"),
        "1.4b": (2, "0-21: -6.14 (22/22), 22: +0.37 (0/1), 23-24: +0.24 (1/2), D: +1.14 (1/25), H: +1.17 (0/25)"),
        "2.8b": (1, "0-21: -1.52 (22/22), 22: -0.17 (1/1), 23-24: +0.00 (1/2), H: +0.10 (10/25)")}
    cell, best = {}, {}
    F["pool_A"] = {"batches": {}}
    for m in printed:
        d, pos, gates = screen(f"{OTD}/runs/e2_pythia-{m}")
        i, k = np.unravel_index(d.mean(-1).argmin(), d.shape[:2])
        best[m] = (pos[i], gates[k])
        cell[m] = {"A": 1e3 * d[i, k]}
        for p, path in (("D", f"{R4B}/runs/r4b_e2_pythia-{m}_D"), ("H", f"{R345}/runs/r4_e2_pythia-{m}")):
            if os.path.isdir(path):
                d, pos, gates = screen(path)
                cell[m][p] = 1e3 * d[pos.index(best[m][0]), gates.index(best[m][1])]
    say("Pythia, best cell of the small-gate screens on A: position 5, 2, 2, 1 (410m, 1b, 1.4b, 2.8b), gamma = 0.1",
        all(best[m] == (printed[m][0], 0.1) for m in printed))
    for m in printed:
        v = {"0-21": cell[m]["A"][:22], "22": cell[m]["A"][22:23], "23-24": cell[m]["A"][23:],
             **{p: cell[m][p] for p in "DH" if p in cell[m]}}
        F["pool_A"]["batches"][m] = {k: {"mean": float(x.mean()), "falls": int((x < 0).sum()), "of": len(x)}
                                     for k, x in v.items()}
        found = ", ".join(f"{k}: {x.mean():+.2f} ({(x < 0).sum()}/{len(x)})" for k, x in v.items())
        say(f"  {m} in 1e-3 nats (in how many batches the loss falls), batches {printed[m][1]}", found == printed[m][1])

    T = {t["pool"]: t["batches"] for t in load(OTD, "runs/r9/pool_tokens/pool_tokens.json")["results"]
         if t["tokenizer"] == "pythia"}
    T = {"A": T["pool_A"], "D": T["D_sel"], "H": T["H_sel"]}
    largest = len({t["max_doc"] for t in T["A"][:22]})
    kinds, share = {p: {} for p in T}, []
    for p in T:
        for kind in ("Github", "FreeLaw", "Pile-CC"):
            b = [t for t in T[p] if t["dominant_subset"] == kind]
            share += [t["dominant_subset_share"] for t in b]
            kinds[p][kind] = {"mean": float(cell["1.4b"][p][[t["batch"] for t in b]].mean()), "batches": len(b)}
    F["pool_A"].update(largest_documents_of_batches_0_to_21=largest, by_subset_1_4b=kinds,
                       share_of_that_subset=[min(share), max(share)])
    row = {p: ", ".join(f"{x['mean']:+.1f} ({x['batches']})" for x in kinds[p].values()) for p in T}
    say("  the batches 0-21 have 18 different largest documents", largest == 18)
    say("  1.4b by the subset with the largest share of a batch, GitHub, FreeLaw, Pile-CC: A -7.9, -6.7, -4.9 (7, 4, 6),",
        row["A"] == "-7.9 (7), -6.7 (4), -4.9 (6)")
    say("    D +1.0, +0.9, +1.4 (3, 3, 6 batches), H +1.8, +1.2, +0.9 (2, 4, 2); that share is 23-100 %",
        row["D"] == "+1.0 (3), +0.9 (3), +1.4 (6)" and row["H"] == "+1.8 (2), +1.2 (4), +0.9 (2)"
        and is_(100 * min(share), 0, "23") and is_(100 * max(share), 0, "100"))

    # the 35 positions of GPT-2 Large in the two pipelines
    ref = load(ROOT, "otbli/results/small_gamma_gpt2_full/small_gamma_gpt2-large.json")["results"]
    d, pos, gates = screen(OTD + "/runs/e5_poolA")
    x = {g: np.array([next(q["dL"] for q in r["records"] if abs(q["gamma"] - g) < 1e-9) for r in ref])
         for g in gates if g > 0}
    y = {g: d[:, gates.index(g)].mean(-1) for g in x}
    r = {g: pearson(x[g], y[g]) for g in x}
    a, b = x[0.1], y[0.1]
    z = {"pearson": r, "spearman": spearman(a, b), "slope": float(r[0.1] * b.std() / a.std())}
    F["pool_A"]["two_pipelines"] = z
    say("GPT-2 Large, extended against reference pipeline at gamma = 0.1: Spearman 0.988, Pearson 0.993, slope 0.99,",
        [q["i"] for q in ref] == pos == list(range(35)) and is_(z["spearman"], 3, "0.988") and is_(r[0.1], 3, "0.993")
        and is_(z["slope"], 2, "0.99"))
    say("  the same 16 positions lower the loss, position 11 the most; Pearson 0.993-0.994 at each of the seven gates",
        ((a < 0) == (b < 0)).all() and (b < 0).sum() == 16 and a.argmin() == b.argmin() == 11 and len(r) == 7
        and is_(min(r.values()), 3, "0.993") and is_(max(r.values()), 3, "0.994"))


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
    R = {r: unpack(f"review/{r}/{r}_results.tgz", tmp) for r in ("r2", "r10", "r11", "r12", "r13")}
    full = [OTD + "/review/r1/runs/r1_*", R["r2"] + "/runs/r2_*", R345 + "/runs/r[34]_*", R4B + "/runs/r4b_*"]
    full = sorted(f for d in full for f in glob.glob(d + "/summary.json") if "latency" not in f)
    others = [R345 + "/runs/r5_locked_gpt2/records_*.json", OTD + "/runs/r8/*/*/summary.json"]
    others += [f"{R[r]}/runs/{r}/{d}/summary.json" for r in ("r10", "r11", "r12", "r13") for d in ("*/*", "*/stage2/*")]
    prices()
    closest()
    repeats()
    costs(full, sorted(f for p in others for f in glob.glob(p)))
    documents()
    r8()
    r5(R345)
    pythia(R345, R4B)
    profiles(R345, R4B)
    pool_a(R345, R4B)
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
