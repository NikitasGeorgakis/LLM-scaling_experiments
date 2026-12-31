#!/usr/bin/env python3
"""Post hoc sensitivity checks on the archived OT-BLI experiments.

Run python3 -I sensitivity_checks.py /path/to/ot_depth_runs (or the repo root).
Requires Python >=3.10, NumPy, SciPy and the sibling otbli/results/ directory.
Reads only stored data. No model, network or GPU is used.

These diagnostics do not alter the primary selection or confirmation rules.
Bootstrap intervals use a working assumption of independent sampling of the
specified units. No finite-sample guarantee follows from the tail adjustment.
"""
import argparse
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import tarfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

DELTA = 0.001
DRAWS = 500_000
CLUSTER_DRAWS = 200_000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def wrong_tail(x, cutoff, bins):
    """Bracket Pr(bootstrap mean <= cutoff) up to FFT roundoff.

    The sum of n rounded-down observations underestimates the true sum
    by at most n mesh units. The n-fold convolution uses enough padding
    to avoid cyclic aliasing.
    """
    x = np.asarray(x, dtype=float) - cutoff
    if x.min() > 0:
        return 0., 0.
    if x.max() <= 0:
        return 1., 1.
    n = len(x)
    a = np.floor(bins * x / np.max(np.abs(x))).astype(int)
    hist = np.bincount(a - a.min()) / n
    size = next_fast_len(n * (len(hist) - 1) + 1)
    prob = irfft(rfft(hist, size)**n, size)
    end = -n * a.min() + 1
    return tuple(float(prob[:max(0, k)].sum()) for k in (end - n, end))


def passes(x, cutoff, alpha):
    """Is the lower alpha-quantile strictly above cutoff?"""
    for bins in (4096, 16384, 65536):
        low, high = wrong_tail(x, cutoff, bins)
        if high < alpha - 1e-10:
            return True
        if low > alpha + 1e-10:
            return False
    raise ArithmeticError("Ambiguous tail. Refine the convolution mesh.")


def r14(root):
    """Reproduce the 44 cell intervals, then recover the 78 paired vectors."""
    pairs, cells = {}, set()
    flips = 0
    with tarfile.open(root / "review/r14/r14_results.tgz", "r:gz") as tf:
        for name in sorted(tf.getnames()):
            if not name.endswith("/oos.json"):
                continue
            job = json.load(tf.extractfile(name))
            check((job["n_batches"], job["boot"], job["delta"]) == (40, 10000, DELTA), name)
            stream = io.BytesIO(tf.extractfile(name[:-5] + "_per_batch.npz").read())
            with np.load(stream, allow_pickle=False) as z:
                base = z["base"].astype(float)
                check(base.shape == (40,) and np.all(base > 0) and np.isfinite(base).all(), name)
                np.testing.assert_array_equal(base, job["base_losses"])
                for k, cell in enumerate(job["cells"]):
                    key = cell["screen"], cell["arm"]
                    check(key not in cells and cell["selection_pool_sha256"] != job["pool_sha256"], key)
                    cells.add(key)
                    d = z["__".join(key)].astype(float)
                    check(d.shape == (40,) and np.isfinite(d).all(), key)
                    check(abs(d.mean() - cell["dL_conf"]) < 1e-12, key)
                    # Same resampling indices for both ratios, original R14 seeds.
                    idx = np.random.default_rng(7 + k).integers(40, size=(10000, 40))
                    means = d[idx].mean(axis=1)
                    tails = [0.025, 0.975]
                    fixed = np.quantile(100 * means / base.mean(), tails)
                    joint = np.quantile(100 * means / base[idx].mean(axis=1), tails)
                    np.testing.assert_allclose(fixed, 100 * np.asarray(cell["ci"]) / base.mean(),
                                               atol=1e-12, rtol=0)
                    flips += int(np.any(np.sign(fixed) != np.sign(joint)))
                    if key == ("gpt2-large_A", "copy_next"):
                        np.testing.assert_allclose([fixed, joint], [[-1.97153, -0.04253],
                                                                    [-1.83736, -0.04502]],
                                                   atol=5e-6, rtol=0)
                        print("GPT-2 Large A to C, copy, interval as % of base loss")
                        print(f"  fixed [{fixed[0]:.6f}, {fixed[1]:.6f}], "
                              f"joint [{joint[0]:.6f}, {joint[1]:.6f}]")
                for row in job["pairs"]:
                    key = row["screen"], row["first"], row["second"]
                    screen, a, b = key
                    d = z[screen + "__" + a] - z[screen + "__" + b]
                    check(key not in pairs and abs(d.mean() - row["mean"]) < 1e-12, key)
                    pairs[key] = d
    check(("gpt2-large_A", "copy_next") in cells and (flips, len(cells)) == (0, 44),
          "R14 denominator check")
    print(f"Changed interval signs with paired denominators: {flips}/{len(cells)}")
    results = rows(root / "results/pairs.csv")
    index = {(r["screen"], r["first"], r["second"]): r for r in results}
    check(len(pairs) == len(results) == 78 and pairs.keys() == index.keys(), "R14 pairs")
    for key, d in pairs.items():
        check(np.isclose(d.mean(), float(index[key]["mean"]), rtol=1e-5, atol=1e-12), key)
    unique = len({d.tobytes() for d in pairs.values()})
    repeated = [pairs[("gpt2-large_" + s, "barycenter", "naive")] for s in ("A", "E")]
    check(unique == 77 and np.array_equal(*repeated), "R14 repeated contrast")
    print(f"R14: {len(pairs)} contrasts, {unique} distinct vectors "
          "(GPT-2 Large A/E, entropic minus naive, repeated on C)")
    reported = {key for key, row in index.items() if int(row["differs"])}
    lost = {("gpt2-large_D", "hard_ot", "barycenter"),
            ("gpt2-large_H", "hard_ot", "barycenter"),
            ("gpt2-large_H", "barycenter", "naive")}
    check(len(reported) == 23 and lost <= reported, "Published R14 decisions")
    # Orient each paired difference toward its estimated sign. Independently
    # check both tails for exclusion of the entire interval [-delta, delta].
    for block in (1, 4):
        for mult in (1, len(pairs)):
            threshold = 0.025 / mult
            chosen, beyond = set(), set()
            for key, d in pairs.items():
                x = d.reshape(-1, block).mean(axis=1)
                if abs(d.mean()) >= DELTA and passes(np.sign(d.mean()) * x, 0., threshold):
                    chosen.add(key)
                if passes(x, DELTA, threshold) or passes(-x, DELTA, threshold):
                    beyond.add(key)
            exact = sorted(s for s, a, b in chosen if (a, b) == ("hard_ot", "barycenter"))
            expected = reported if mult == 1 else reported - lost
            check(chosen == expected and len(beyond) == 19 and beyond <= chosen,
                  f"R14 sensitivity, block={block}, tail={threshold}")
            check(len(exact) == (5 if mult == 1 else 3), "Exact vs entropic")
            print(f"Block size {block}, tail {threshold:.9f}: {len(chosen)}/78 pass, "
                  f"{len(beyond)}/78 intervals wholly outside [-delta,delta]")
            print(f"  Exact vs entropic {len(exact)}/10: {', '.join(exact)}")
    print("Excluded by the adjusted tails at both block sizes:")
    for s, a, b in sorted(lost):
        print(f"  {s}: {a} minus {b}")


def cost(root):
    """Remove only the parameter and memory charges for a hypothetical tied copy.

    As in results/make_results.py, use dL/L0, dropping epsilon_L, and the
    corrected costs in ceff.csv. The six-significant-digit grid CSVs account
    for the rounding tolerance. Where KL and drift were not stored, omitting
    both gives a lower bound on the score and an upper bound on break-even q.
    """
    tables = root / "results"
    costs = {r["model"].lower(): (float(r["param_share"]), float(r["latency"]))
             for r in rows(tables / "ceff.csv")}
    q = {k: (p + t) / (3*p + t) for k, (p, t) in costs.items()}
    summary = rows(tables / "summary.csv")
    check(len(summary) == 130 and len(costs) == 6, "Screen and model counts")
    counts, worst, low, keys = Counter(), {}, {}, set()
    for row in summary:
        model = row["model"].lower()
        p, t = costs[model]
        screen = row["screen"]
        grid = rows(tables / row["experiment"] / (screen + ".csv"))
        check(len(grid) == int(row["points"]) and int(row["gates_kept"]) == 0, screen)
        revision = "main" if row["revision"] == "step143000" else row["revision"]
        for rec in grid:
            gamma = float(rec["gamma"])
            check(gamma > 0, screen)
            keys.add((model, revision, row["pool"], row["construction"], int(rec["position"]), gamma))
            relative = float(rec["dL_pct_of_L0"]) / 100
            charge = (3*p + t) / 8
            floor = relative + 0.01*gamma**2 + charge
            detail = "J" in rec
            penalty = 2*float(rec["KL"]) + float(rec["D_rep"]) if detail else 0.
            score = floor + penalty
            target = float(rec["J" if detail else "J_lower_bound"])
            check(np.isclose(score, target, rtol=1e-5, atol=1e-10), screen)
            kind = "full" if detail else "bound"
            counts[kind] += 1
            low[kind] = min(low.get(kind, np.inf), score)
            low["floor"] = min(low.get("floor", np.inf), floor)
            if row["construction"] == "copy_next":
                counts["copy_" + kind] += 1
                worst[kind] = max(worst.get(kind, -np.inf), 1 - score / charge)
                low["tied_" + kind] = min(low.get("tied_" + kind, np.inf), score - p/4)
    check(counts == {"bound": 5257, "full": 11920, "copy_full": 1080, "copy_bound": 245}
          and len(keys) == 14479, "Grid counts")
    check(min(low.values()) > 0 and min(q.values()) > max(worst.values()), "Tied-copy scores")
    np.testing.assert_allclose([min(q.values()), worst["full"], worst["bound"]],
                               [.510033, .207720, .315136], rtol=0, atol=5e-7)
    print(f"Positive-gate rows: {counts['full'] + counts['bound']}, {len(keys)} distinct keys")
    print(f"Minimum loss plus compute and gate charges: {low['floor']:.9f}")
    for kind in ("full", "bound"):
        print(f"  {kind}: {counts[kind]} rows, minimum {low[kind]:.9f}")
        print(f"  copy_next {kind}: {counts['copy_' + kind]} rows, "
              f"max break-even q {worst[kind]:.6f}, minimum tied score {low['tied_' + kind]:.9f}")
    print("Hypothetical tied-copy price multipliers (no new timing):")
    for model in sorted(q):
        print(f"  {model}: {q[model]:.6f}")


def subset_minimum(pool, records, expected, boundary):
    """Minimum over equally weighted subsets of k distinct observed batches.

    At each point choose its k smallest observed differences. Their mean
    is nondecreasing with k, and so is the minimum over the recorded points.
    No independence assumption, replacement or rerunning of selection.
    """
    keys = list(records)
    x = np.asarray(list(records.values()), dtype=float)
    check(x.shape == (len(keys), 25) and np.isfinite(x).all(), pool)
    partial = np.sort(x, axis=1).cumsum(axis=1) / np.arange(1, 26)
    worst = partial.min(axis=0)
    check(np.all(np.diff(worst) >= -1e-14) and worst[-1] > -DELTA, pool)
    k0 = int(np.flatnonzero(worst > -DELTA)[0]) + 1
    check(k0 == expected, f"{pool}: unexpected subset threshold")
    np.testing.assert_allclose(worst[k0-2:k0], boundary, rtol=0, atol=5e-9)
    print(f"R8 {pool}, {len(keys)} points: fewest batches guaranteeing observed mean "
          f"> -0.001 at every point: {k0}")
    for k in sorted({1, k0 - 1, k0, 20, 25}):
        label = keys[np.argmin(partial[:, k-1])]
        print(f"  k={k:2}, minimum {worst[k-1]:+.11f} nats at {label}")
    return x


def maxt(x, group, draws):
    """First or last 24 batches. Resample units of 1 or 2 batches jointly
    across points. Use the standard error of the group means and recompute
    it in every resample. Match multiplicity.py for near-zero variance.
    """
    x = x.reshape(len(x), 24 // group, group).mean(axis=2)
    n = x.shape[1]
    mu = x.mean(axis=1)
    se = x.std(axis=1, ddof=1) / np.sqrt(n)
    check(np.all(se > 0), "Constant R8 point")
    z = ((x - mu[:, None]) / x.std(axis=1, keepdims=True)).T
    z2 = z*z
    rng = np.random.default_rng(0)
    maxima = np.empty(draws)
    for start in range(0, draws, 1000):
        w = rng.multinomial(n, np.full(n, 1/n), size=min(draws-start, 1000)) / n
        m = w @ z
        v = w @ z2 - m*m
        t = np.divide(m, np.sqrt(np.maximum(v, 0)/(n-1)), out=np.zeros_like(m), where=v > 1e-12)
        maxima[start:start+len(w)] = t.max(axis=1)
    c = np.quantile(maxima, 0.95)
    return c, mu - c*se


def unequal_groups(x, singleton, draws):
    """All 25 batches in 12 adjacent pairs and one singleton.

    For G group sums S_g and sizes n_g, use mu = sum(S_g)/N, N = sum(n_g),
    SE^2 = G/(G-1) * sum((S_g-mu*n_g)^2)/N^2. On joint resampling of groups
    (multiplicities w), recompute N, mu and SE, then take the maximum of
    (mu* - mu)/SE* over points. Scaling centred group totals by their SD
    cancels in this ratio. Small numbers of groups can destabilise SE*.
    """
    n = 13
    sizes = np.array([1.] + [2.]*12)
    if singleton == "last":
        sizes = sizes[::-1]
    starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(int)
    mu = x.mean(axis=1)
    residual = np.add.reduceat(x - mu[:, None], starts, axis=1).T
    se = np.sqrt(n/(n-1) * (residual**2).sum(axis=0)) / 25
    check(np.all(se > 0), "Constant R8 point")
    z = residual / residual.std(axis=0)
    z2, zn = z*z, z*sizes[:, None]
    rng = np.random.default_rng(0)
    maxima = np.empty(draws)
    for start in range(0, draws, 1000):
        w = rng.multinomial(n, np.full(n, 1/n), size=min(draws-start, 1000)).astype(float)
        numerator = w @ z
        delta = numerator / (w @ sizes)[:, None]
        ss = w @ z2 - 2*delta*(w @ zn) + delta**2 * (w @ (sizes**2))[:, None]
        stat = np.divide(numerator, np.sqrt(np.maximum(ss, 0)*n/(n-1)),
                         out=np.zeros_like(delta), where=ss > n*1e-12)
        maxima[start:start+len(w)] = stat.max(axis=1)
    c = np.quantile(maxima, .95)
    return c, mu - c*se


def resampling(x, draws):
    """Check all six sensitivity analyses against the reported precision."""
    check(x.shape == (750, 25), "R8 fixed family")
    if not draws:
        print("Skipped R8 resampling (--draws 0).")
        return
    print("R8 FineWeb-Edu, 750 fixed points, seed 0 per case")
    cases = [("first 24", 0, 1, 4.136798, -.000438527, 0),
             ("first 24", 0, 2, 7.059817, -.017161339, 7),
             ("last 24", 1, 1, 4.140912, -.000471617, 0),
             ("last 24", 1, 2, 6.160101, -.008914977, 3),
             ("first", 0, 0, 5.875545, -.006280466, 1),
             ("last", 0, 0, 6.326436, -.007978831, 2)]
    for label, start, group, ref_c, ref_min, ref_count in cases:
        if group:
            n = draws
            c, lower = maxt(x[:, start:start+24], group, n)
            tag = f"{label}, group size {group}"
        else:
            n = min(draws, CLUSTER_DRAWS)
            c, lower = unequal_groups(x, label, n)
            tag = f"all 25, singleton {label}"
        count = int(np.count_nonzero(lower <= -DELTA))
        print(f"  {tag}, {n} draws: c={c:.6f}, min {lower.min():.9f} nats, "
              f"lower bounds <= -delta: {count}/750")
        if draws == DRAWS:
            check(count == ref_count and abs(c - ref_c) < 1e-5
                  and abs(lower.min() - ref_min) < 1e-8, tag)


def r8_grid(root, pool):
    """Validate the fixed grid and the optional adaptive refinement separately."""
    grid = [0., .0001, .0003, .001, .003, .01, .03, .1, .2, .5, 1.]
    refinement = [0., .05, .075, .1, .15, .2, .3, .4, .5, .75, 1.]
    fixed, extra = {}, {}
    match = None
    for arm in ("otdus_released", "otdus_aligned", "barycenter", "naive", "copy_next"):
        folder = "pile_H"
        if pool == "fwe_sel":
            folder = "fwe_sel_otdus" if arm.startswith("otdus") else "fwe_sel_ours"
        base = root / "runs/r8" / folder / arm
        meta = json.loads((base / "summary.json").read_text(encoding="utf8"))
        current = meta["revision"], meta["pool_sha256"], meta["base_sel_losses"]
        if match is None:
            match = current
        check(current == match and len(current[-1]) == 25 and meta["arm"] == arm
              and meta["pool_tag"] == pool, f"Unmatched R8 batches: {base}")
        check(meta["n_retained_screen"] == meta["n_retained_refine"] == 0, base)
        with np.load(base / "screen.npz", allow_pickle=False) as z:
            diffs, positions = z["diffs"], z["positions"].tolist()
            check(sorted(positions) == list(range(15)) and z["gammas"].tolist() == grid
                  and diffs.shape == (15, 11, 25) and np.all(diffs[:, 0] == 0), base)
            for i, pos in enumerate(positions):
                for j, g in enumerate(grid[1:], 1):
                    rec = meta["records"][str(pos)][str(g)]
                    check(abs(diffs[i, j].mean() - rec["dL_raw"]) < 1e-12, (arm, pos, g))
                    fixed[arm, pos, g] = diffs[i, j]
        if pool == "fwe_sel":
            check(len(set(meta["refine_at"])) == 3, base)
            with np.load(base / "refine.npz", allow_pickle=False) as z:
                for pos in meta["refine_at"]:
                    diffs = z[f"diffs_i{pos}"]
                    check(pos in positions and z[f"rgrid_i{pos}"].tolist() == refinement
                          and diffs.shape == (11, 25), base)
                    for g, row in zip(refinement[1:], diffs[1:]):
                        key = arm, pos, g
                        rec = meta["refine"][str(pos)]["records"][str(g)]
                        check(abs(row.mean() - rec["dL_raw"]) < 1e-12, key)
                        if key in fixed:
                            np.testing.assert_array_equal(row, fixed[key])
                        else:
                            extra[key] = row
    check(len(fixed) == 750 and len(extra) == (90 if pool == "fwe_sel" else 0), pool)
    return fixed, extra


def r8(root, draws):
    fixed, extra = r8_grid(root, "fwe_sel")
    x = subset_minimum("FineWeb-Edu fixed", fixed, 2, [-.00112271, -.00090563])
    resampling(x, draws)
    subset_minimum("FineWeb-Edu all", {**fixed, **extra}, 3, [-.00101352, -.00094612])
    h, _ = r8_grid(root, "pile_H_sel")
    subset_minimum("Pile H fixed", h, 6, [-.00103645, -.00093706])


def accuracy(root):
    """Aggregate over questions, not subject averages."""
    for model, expected in (("pythia-410m", 2115), ("pythia-1b", 2144)):
        path = root.parent / "otbli/results/results_standard_suite" / f"task_gate_{model}.json"
        counts = json.loads(path.read_text(encoding="utf8"))["per_task_baseline"]
        tasks = [v for k, v in counts.items() if k.startswith("mmlu")]
        n = sum(t["n"] for t in tasks)
        k = sum(round(t["acc"]*t["n"]) for t in tasks)
        check((len(tasks), n, k) == (57, 9183, expected), path)
        print(f"MMLU {model}: {k}/{n} = {100*k/n:.5f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--draws", type=int, default=DRAWS,
                        help="Max-t draws per 24-batch case. All-25 cases use up to 200000. "
                             "Non-default runs are exploratory. Use 0 to skip resampling.")
    args = parser.parse_args()
    if args.draws < 0:
        parser.error("--draws must be nonnegative")
    root = args.root.resolve()
    if (root / "ot_depth_runs").is_dir():
        root = root / "ot_depth_runs"
    r14(root)
    cost(root)
    r8(root, args.draws)
    accuracy(root)
    if args.draws == DRAWS:
        print("All post hoc checks passed.")
    else:
        print("Exploratory run. Re-run without --draws to check the published simulation.")


if __name__ == "__main__":
    main()
