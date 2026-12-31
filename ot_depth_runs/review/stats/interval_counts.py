#!/usr/bin/env python3
"""The counts of 95% intervals below or above zero in the paper, without resampling.

An interval of the paper is the percentile bootstrap of a mean of n paired differences. When one of its ends
is very close to zero, the sign of that end can depend on the seed. The resampled mean is the mean of n
independent draws from the n differences, so its distribution is an n-fold convolution, computed here with
the FFT. The differences are first rounded down to a grid of step h: the mean of the rounded values is at most
h below the true one, which gives a lower and an upper bound for every tail probability and every end. The
grid is refined until the bounds decide on which side of zero the interval lies.

usage: python3 -I interval_counts.py <repository root>

Prints every statement with "ok" if the stored files give it and "FAIL" if not; the exit status is 1 if one
fails. The archives are unpacked into a temporary directory. No model is evaluated. Needs numpy; takes
less than a minute."""
import collections
import glob
import json
import os
import sys
import tarfile
import tempfile

import numpy as np

ROOT = sys.argv[1]
OTD = os.path.join(ROOT, "ot_depth_runs")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(OTD, "results"))
import make_results as M  # noqa: E402

DELTA = 1e-3                                # materiality margin, nats
STEPS = [512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]
statements, decided = [], []


# ---------------------------------------------------------------- the distribution of the resampled mean
def law(d, bits):
    """Grid (origin lo, step h) and probabilities of the sum of n draws from the rounded values."""
    d = np.asarray(d, dtype=float)
    n, lo = len(d), d.min()
    h = (d.max() - lo) / 2 ** bits
    k = np.floor((d - lo) / h).astype(np.int64)
    k = np.maximum(k - (k * h + lo > d), 0)                                  # never above the value
    top = int(k.max())
    size = 1 << int(n * top).bit_length()
    p = np.bincount(k, minlength=top + 1) / n
    s = np.fft.irfft(np.fft.rfft(p, size) ** n, size)[:n * top + 1]
    return n, lo, h, np.cumsum(s)


def tails(d, bits):
    """Bounds of P(mean >= 0) and of P(mean <= 0)."""
    n, lo, h, c = law(d, bits)
    upto = lambda t: 0.0 if t < 0 else float(c[min(int(t), len(c) - 1)])     # P(grid sum <= t)
    z = -n * lo / h                                                          # the grid sum at which the mean is 0
    return (1 - upto(np.ceil(z) - 1), 1 - upto(np.ceil(z - n) - 1)), (upto(np.floor(z - n)), upto(np.floor(z)))


def ends(d, bits=19):
    """The two ends of the interval, each as (lower bound, upper bound)."""
    n, lo, h, c = law(d, bits)
    return [(lo + h * k / n, lo + h * k / n + h) for k in (int(np.searchsorted(c, q)) for q in (0.025, 0.975))]


def side(d):
    """'below', 'above' or 'includes' zero."""
    for bits in range(13, 23, 2):
        ge, le = tails(d, bits)
        s = ("below" if ge[1] < 0.025 - 1e-6 else "above" if le[1] < 0.025 - 1e-6
             else "includes" if min(ge[0], le[0]) > 0.025 + 1e-6 else None)
        if s:
            decided.append(s)
            return s
    raise ValueError("not decided on the finest grid")


# ---------------------------------------------------------------- helpers
def say(where, text, holds):
    statements.append(bool(holds))
    print(f"{'ok  ' if holds else 'FAIL'}  {where:<22} {text}", flush=True)


def unpack(rel, tmp):
    d = os.path.join(tmp, os.path.basename(rel).split("_results")[0])
    os.makedirs(d)
    with tarfile.open(os.path.join(OTD, rel)) as t:
        for m in t.getmembers():
            assert not (m.name.startswith("/") or ".." in m.name.split("/")), m.name
        t.extractall(d, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(d)
    return os.path.join(d, "runs")


def load(*path):
    with open(os.path.join(*path)) as f:
        return json.load(f)


def screen(folder):
    """positions, gates and differences [position, gate, batch] of a screen"""
    z = np.load(os.path.join(folder, "screen.npz"))
    return [int(p) for p in z["positions"]], [round(float(g), 9) for g in z["gammas"]], z["diffs"].astype(float)


def count(sides):
    c = collections.Counter(sides)
    return c["below"], c["above"], c["includes"]


class Grid(M.Results):
    """The best cells in sample, from results/make_results.py, without writing its tables."""

    def write(self, *a):
        pass


def best_cells(tmp):
    st = M.Store(OTD)
    q = Grid(st, M.ceff_table(st), tmp)
    for step in (q.first_screens, q.full_screens, q.later_screens, q.r5, q.constructions):
        step()
    # Use the same locked batch vectors as the means and intervals in constructions.csv.
    return q.selection_batches


# ---------------------------------------------------------------- the statements, in the order of the paper
def ten_screens(r14, tmp):
    """Sections 4.3 and 4.4, Appendix D.5, Tables 1 and 7."""
    d = {}
    for f in sorted(glob.glob(os.path.join(r14, "r14/*/oos.json"))):
        z, cells = np.load(f.replace("oos.json", "oos_per_batch.npz")), load(f)["cells"]
        for c in cells:
            v = z[f"{c['screen']}__{c['arm']}"].astype(float)
            d[(c["screen"], c["arm"])] = v - z["base"] if abs(v.mean()) > 1 else v      # losses, or differences
    s = {k: side(v) for k, v in d.items()}
    of = lambda m: count(v for k, v in s.items() if k[0].startswith(m))
    say("4.3, D.5", "44 best cells on the confirmation pools: 15 below zero, 15 above, 14 include it", count(s.values()) == (15, 15, 14))
    say("4.3", "GPT-2 Large: 14 of 16 below zero", of("gpt2")[0] == 14 and sum(of("gpt2")) == 16)
    say("4.3", "Pythia: none of 16 below zero, 14 above, 2 include it", of("pythia") == (0, 14, 2))
    say("4.3", "Llama-3.2-1B: of 12 only copy_next on FineWeb-Edu below zero",
        [k for k, v in s.items() if k[0].startswith("llama") and v == "below"] == [("llama-3.2-1b_FWE", "copy_next")])
    inside = {k for k, v in best_cells(tmp).items() if side(v) == "includes"}
    say("Tables 1, 7", "best cells in sample whose interval includes zero: 6 of 44", inside == {
        ("gpt2-large_A", "hard_ot"), ("pythia-1b_A", "naive"), ("llama-3.2-1b_FWE", "barycenter"),
        ("llama-3.2-1b_FWE", "naive"), ("llama-3.2-1b_FWE", "otdus_released"), ("llama-3.2-1b_H", "otdus_released")})

    better = {}                                                              # (screen, first, second): the first is better
    for scr in {k[0] for k in d}:
        for a in d:
            for b in d:
                if a[0] == b[0] == scr and a[1] < b[1]:
                    x = d[a] - d[b]
                    if abs(x.mean()) >= DELTA and side(x) != "includes":
                        better[(scr,) + ((a[1], b[1]) if x.mean() < 0 else (b[1], a[1]))] = True
    wins = lambda a, b: {k[0] for k in better if k[1:] == (a, b)}
    say("4.4, D.5", "exact barycenter better than the entropic one: GPT-2 Large on D, Pythia-1b, 1.4b, 2.8b; worse on H",
        wins("hard_ot", "barycenter") == {"gpt2-large_D", "pythia-1b_A", "pythia-1.4b_A", "pythia-2.8b_A"}
        and wins("barycenter", "hard_ot") == {"gpt2-large_H"})
    say("4.4", "exact barycenter and unmatched average differ on no screen", not wins("hard_ot", "naive") | wins("naive", "hard_ot"))
    say("4.4", "entropic barycenter better than the unmatched average on H, worse on D and three Pythia sizes",
        wins("barycenter", "naive") == {"gpt2-large_H"}
        and wins("naive", "barycenter") == {"gpt2-large_D", "pythia-1b_A", "pythia-1.4b_A", "pythia-2.8b_A"})
    gpt = {"gpt2-large_D", "gpt2-large_E", "gpt2-large_H"}
    say("4.4, D.5", "copy_next better than each of the other three on D, E and H of GPT-2 Large, and than the exact one on A",
        all(gpt <= wins("copy_next", c) for c in ("hard_ot", "barycenter", "naive"))
        and "gpt2-large_A" in wins("copy_next", "hard_ot"))
    say("D.5", "copy_next better than the entropic barycenter for the three larger Pythia sizes; no pair differs for Pythia-410m",
        {k for k in wins("copy_next", "barycenter") if "pythia" in k} == {"pythia-1b_A", "pythia-1.4b_A", "pythia-2.8b_A"}
        and not any(k[0] == "pythia-410m_A" for k in better))
    say("4.4, 4.6", "no R14 pair meets both comparison criteria on Llama-3.2-1B", not any(k[0].startswith("llama") for k in better))
    return d, s


def otdus():
    """Section 4.6 and Table 2."""
    k, best = [], {}
    for f in sorted(glob.glob(os.path.join(OTD, "runs/r8/fwe_sel_*/*/screen.npz"))):
        arm = os.path.dirname(f)
        p, g, d = screen(arm)
        k += [side(x) for x in d[:, g.index(1.0)]]
        # Match the constrained search in run_screen_r8.py, including the
        # six additional gates at each selected position and the tie-break.
        meta = load(arm, "summary.json")
        points = {}
        with np.load(f) as z:
            eligible = z["feasible"].astype(bool)
        for row, pos in enumerate(p):
            for col, gate in enumerate(g):
                if gate > 0 and eligible[row, col]:
                    points[gate, pos] = d[row, col]
        with np.load(os.path.join(arm, "refine.npz")) as z:
            for pos in meta["refine_at"]:
                records = meta["refine"][str(pos)]["records"]
                for gate, v in zip(z[f"rgrid_i{pos}"], z[f"diffs_i{pos}"]):
                    if gate > 0 and gate not in g and records[str(float(gate))]["feasible"]:
                        points[float(gate), pos] = v.astype(float)
        gate, pos = min(points, key=lambda key: (points[key].mean(), *key))
        v, chosen = points[gate, pos], meta["loss_only"]
        if ((gate, pos) != (chosen["gamma"], chosen["i"]) or
                v.mean() >= 0 or abs(v.mean() - chosen["dL_sel"]) > 1e-12):
            raise ValueError(f"R8 loss-only selection mismatch in {arm}")
        best[os.path.basename(arm)] = side(v)
    say("4.6, Table 2", "every interval at gamma = 1 lies above zero: 75 of 75", count(k) == (0, 75, 0))
    say("4.6, Table 2", "largest reduction of each arm in sample: only that of copy_next has an interval below zero",
        [a for a in best if best[a] == "below"] == ["copy_next"] and sum(v == "includes" for v in best.values()) == 4)
    z = np.load(os.path.join(OTD, "runs/r8/fwe_conf/oos_per_batch.npz"))
    arms = ("copy_next", "barycenter", "naive", "otdus_released", "otdus_aligned")
    a = {arm: z[arm + "__lossonly"].astype(float) for arm in arms}
    say("4.6", "locked cells: copy_next below zero, the other four include it",
        {x for x in a if side(a[x]) == "below"} == {"copy_next"} and sum(side(v) == "includes" for v in a.values()) == 4)
    # An interval that excludes zero is only one component of R8 PLAN section 7.
    pairs = {(x, y): a[x] - a[y] for i, x in enumerate(arms) for y in arms[i + 1:]}
    signs = {pair: side(v) for pair, v in pairs.items()}
    say("4.6", "pointwise copy-minus-other intervals below zero: 4 of 4",
        all(signs["copy_next", x] == "below" for x in arms[1:]))
    say("4.6", "entropic minus OT-DUS released: pointwise interval includes zero",
        signs["barycenter", "otdus_released"] == "includes")
    say("4.6", "all 10 absolute mean differences are below delta, so none meets both R8 criteria",
        len(pairs) == 10 and all(abs(v.mean()) < DELTA for v in pairs.values()))
    return a["copy_next"]


def blocks(d, s, single, llama):
    """Appendix C.2: blocks of four consecutive batches, and batches grouped by their largest document."""
    block = lambda x: x.reshape(-1, 4).mean(1)
    lo, hi = ends(block(single))
    say("C.2", f"single evaluation on pool C, ten blocks: [{1e3 * lo[0]:.1f}, {1e3 * hi[0]:.1f}]e-3 nats",
        [f"{1e3 * x:.1f}" for x in lo + hi] == ["-11.9", "-11.9", "-4.9", "-4.9"])
    lo, hi = ends(block(llama))
    say("C.2", f"copy_next of Llama-3.2-1B, ten blocks: [{1e4 * lo[0]:.1f}, {1e4 * hi[0]:.1f}]e-4 nats",
        [f"{1e4 * x:.1f}" for x in lo + hi] == ["-2.7", "-2.7", "-0.9", "-0.9"])
    gpt = {k: v for k, v in d.items() if k[0].startswith("gpt2")}
    below = {k for k in gpt if s[k] == "below"}
    say("C.2", "with blocks the same 14 of the 16 best cells of GPT-2 Large are below zero",
        {k for k, v in gpt.items() if side(block(v)) == "below"} == below and len(below) == 14)
    pool = next(x for x in load(OTD, "runs/r9/pool_tokens/pool_tokens.json")["results"]
                if x["pool"] == "C_final" and x["tokenizer"] == "gpt2")
    groups = collections.defaultdict(list)
    for b in pool["batches"]:
        groups[b["max_doc"]].append(b["batch"])
    total = lambda x: np.array([x[i].sum() for i in groups.values()])        # the mean and the total have the same sign
    on_c = {k for k in gpt if not k[0].endswith("_H")}
    say("C.2", "with the 29 groups of batches on pool C: the same ten cells and the single evaluation below zero",
        len(groups) == 29 and {k for k in on_c if side(total(gpt[k])) == "below"} == below & on_c
        and len(below & on_c) == 10 and side(total(single)) == "below")


def pools(r4b):
    """Appendix D.4: the gate fixed in advance on three pools, and the grid points read on the fourth pool."""
    k = []
    for x in "ADE":
        p, g, d = screen(os.path.join(OTD, f"review/r1/runs/r1_copy_next_p34_{x}"))
        k.append(side(d[p.index(34), g.index(0.1)] + DELTA))
    say("D.4", "copy_next at position 34, gamma = 0.1, below -delta on pools A, D and E", k == ["below"] * 3)
    s = {x: screen(os.path.join(OTD, f"runs/e5_pool{x}")) for x in "ADE"}
    s["H"] = screen(os.path.join(r4b, "r4b_gpt2_bary_H"))
    gates, k = [g for g in s["A"][1] if 0 < g <= 0.1], []
    for x in s:                                                              # chosen on the mean of the three others
        m = np.mean([s[y][2][:, [s[y][1].index(g) for g in gates]].mean(-1) for y in s if y != x], axis=0)
        i, j = np.unravel_index(np.argmin(m), m.shape)
        k.append(side(s[x][2][i, s[x][1].index(gates[j])]))
    say("D.4", "the four grid points read on the pool that did not choose them are below zero", k == ["below"] * 4)


def single_cells(r345):
    """Appendix D.6: the renumbered, exact and index-wise barycenters, and four constructions at (F12,F13)."""
    ren, exact, naive, alone = [], [], [], {}
    for f in sorted(glob.glob(os.path.join(OTD, "runs/r9/perm/*/diffs.npz"))):
        z = np.load(f)
        g = [round(float(x), 9) for x in z["gammas"]].index(0.1)
        for name in [x[:-5] for x in z.files if x.endswith("_prod")]:
            x = {t: z[f"{name}_{t}"][g].astype(float) for t in ("prod", "perm1", "perm2", "hard", "naive")}
            ren += [side(x["perm1"] - x["prod"]), side(x["perm2"] - x["prod"])]
            exact.append(side(x["hard"] - x["prod"]))
            naive.append(side(x["naive"] - x["prod"]))
            if "pythia-1.4b" in f:
                alone = {t: side(v) for t, v in x.items()}
    say("D.6", "renumbered against screened: 5 of 12 exclude zero", count(ren)[2] == 7 and len(ren) == 12)
    say("4.4, D.6", "exact against screened: worse in four of six cells, better in one, one includes zero", count(exact) == (1, 4, 1))
    say("D.6", "index-wise average against screened: worse in five cells, better in one", count(naive) == (1, 5, 0))
    say("D.6", "Pythia-1.4b, position 2: exact and index-wise include zero, the entropic runs are below",
        alone == {"hard": "includes", "naive": "includes", "prod": "below", "perm1": "below", "perm2": "below"})
    f = os.path.join(r345, "r5_locked_gpt2")
    grid = [round(float(x), 9) for x in load(f, "records_barycenter.json")["grid"]]
    x = {c: np.load(os.path.join(f, f"diffs_{c}.npy")).astype(float) for c in ("barycenter", "naive", "copy_next", "hard_ot")}
    pair = lambda a, b: [side(x[a][grid.index(g)] - x[b][grid.index(g)]) for g in (0.1, 0.2, 0.5, 1.0)]
    say("D.6", "barycenter against naive at gamma = 0.1, 0.2, 0.5, 1", pair("barycenter", "naive") == ["below"] * 3 + ["above"])
    say("D.6", "copy_next against barycenter", pair("copy_next", "barycenter") == ["includes"] * 2 + ["below"] * 2)
    say("D.6", "hard_ot against barycenter", pair("hard_ot", "barycenter") == ["above"] * 2 + ["includes", "below"])


def held_out(r345, r4b):
    """Section 4.5 and Appendix D.8."""
    low, n = 0, collections.Counter()
    for pool, top, pattern in (("H", r345, "r4_e2_pythia-*"), ("D", r4b, "r4b_e2_pythia-*_D")):
        for f in sorted(glob.glob(os.path.join(top, pattern))):
            p, g, d = screen(f)
            low += count(side(x) for x in d[:, g.index(0.1)])[0]
            n[pool] += len(p)
    say("4.5, D.8", "final checkpoints of Pythia: none of 92 positions on H and of 46 on D below zero", low == 0 and dict(n) == {"H": 92, "D": 46})
    below, near, cells = [], {"below": [], "includes": []}, 0
    for step in STEPS:
        f = os.path.join(r345, f"r4_prereg410m_step{step}")
        p, g, d = screen(f)
        base = load(f, "summary.json")["L0_sel"]
        for i, x in zip(p, d[:, g.index(0.1)]):
            cells += 1
            v = side(x)
            if v == "below":
                below.append((step, i, 100 * x.mean() / base))
            if side(x + 4e-6) != "below" and side(x - 4e-6) == "below":      # its upper end is within 4e-6 of zero
                near[v].append(step)
    say("D.8", "Pythia-410m on H: 11 of 207 cells below zero, all by step 2000", len(below) == 11 and cells == 207 and max(below)[0] == 2000)
    say("D.8", f"their largest reduction: {-min(x[2] for x in below):.3f}% of L0", f"{-min(x[2] for x in below):.3f}" == "0.018")
    say("D.8", "the upper end is within 4e-6 nats of zero for one of them, at step 2000, and for three more, at 512, 8000, 32000",
        near == {"below": [2000], "includes": [512, 8000, 32000]})
    p, g, d = screen(os.path.join(r4b, "r4b_gpt2_bary_H"))
    x = d[:, g.index(0.1)]
    k = [side(v) for v in x]
    near = [s for s, v in zip(k, x) if side(v + 1e-5) != "below" and side(v - 1e-5) == "below"]
    say("D.8", "GPT-2 Large on H: 16 of 35 positions below zero; one of them and one of the others end within 1e-5 nats of zero",
        k.count("below") == 16 and len(p) == 35 and sorted(near) == ["below", "includes"])
    slope = {}
    for x, f in (("A", os.path.join(OTD, "runs/e2_pythia-410m")), ("D", os.path.join(r4b, "r4b_e2_pythia-410m_D")),
                 ("H", os.path.join(r345, "r4_e2_pythia-410m"))):
        p, g, d = screen(f)
        j = [i for i, v in enumerate(g) if 0 < v <= 0.01]
        w = np.array([g[i] for i in j])
        slope[x] = side((d[p.index(5)][j] * w[:, None]).sum(0) / (w ** 2).sum())
    say("D.8", "slope at position 5 of Pythia-410m: below zero on A, above on D, includes zero on H",
        slope == {"A": "below", "D": "above", "H": "includes"})


def reference_pipeline():
    """Appendix F.2, Table 12."""
    s = {}
    for r in load(ROOT, "otbli/results/gpt2_baseline_comparison/gpt2_fixed_position_baseline_comparison.json")["results"]:
        if r["selected_gamma"] > 0:
            x = np.asarray(r["paired_confirmation"], dtype=float)
            s[r["method"]] = side(x if x.ndim == 1 else x[:, -1])
    say("F.2, Table 12", "copy_next, hard_ot, barycenter and random seed 2 below zero, naive and random seed 0 include it, duplicate above",
        s == {"copy_next": "below", "hard_ot_midpoint": "below", "barycenter": "below", "random_native_s2": "below",
              "naive_average": "includes", "random_native_s0": "includes", "copy_prev": "above"})


def main():
    with tempfile.TemporaryDirectory() as tmp:
        r14, r345 = unpack("review/r14/r14_results.tgz", tmp), unpack("review/r345/r345_results.tgz", tmp)
        r4b = unpack("review/r4b_r1b/r4b_r1b_results.tgz", tmp)
        f = load(r4b, "r1b_final/final.json")
        single = np.array(f["per_candidate_losses"]["copy_next"]) - np.array(f["base_losses"])
        say("4.3", "the single evaluation on pool C is below zero", side(single) == "below")
        d, s = ten_screens(r14, tmp)
        blocks(d, s, single, otdus())
        pools(r4b)
        single_cells(r345)
        held_out(r345, r4b)
        reference_pipeline()
    print(f"{sum(statements)} of {len(statements)} statements hold; {len(decided)} intervals decided")
    return int(not all(statements))


if __name__ == "__main__":
    sys.exit(main())
