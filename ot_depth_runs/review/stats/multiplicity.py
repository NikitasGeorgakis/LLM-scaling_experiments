#!/usr/bin/env python3
"""The corrections for multiplicity in the paper, with 10,000,000 resamples.

A family is a set of grid points (position, gamma > 0) of one pool. Every resample draws the 25 batches with
replacement, the same for all grid points; the differences of each grid point are centred, and its standard
error is computed again in each resample. The adjusted p of a grid point is the fraction of resamples whose
minimum t over the family is at or below its own t (Westfall and Young); p_global is that of the smallest t.
The simultaneous lower bounds are mean - c * SE, with c the 95% quantile of the maximum t over the family.

usage: python3 -I multiplicity.py <repository root> [<resamples>]

With the default number of resamples it takes a few minutes on four cores, and the standard error of a p
near 0.05 is 0.00007. runs/e5_maxt/maxt_report.json holds the same analysis of the pools A, D and E by
run_maxt.py, with 10,000,000 other resamples.
Prints every statement with "ok" if the stored files give it and "FAIL" if not; the exit status is 1 if one
fails. No model is evaluated. Needs numpy."""
import io
import json
import math
import multiprocessing
import os
import sys
import tarfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                           # one process per core instead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

CHUNK = 20_000
statements, families = [], {}


def say(where, text, holds):
    statements.append(bool(holds))
    print(f"{'ok  ' if holds else 'FAIL'}  {where:<20} {text}", flush=True)


def screen(f):
    z = np.load(f)
    return ([int(p) for p in z["positions"]], [round(float(g), 9) for g in z["gammas"]],
            z["diffs"].astype(float), z["feasible"].astype(bool))


def read_families(root):
    """name -> (labels [(position, gamma)], differences [grid point, batch])"""
    runs = os.path.join(root, "ot_depth_runs/runs")
    out = {}
    for pool in "ADE":
        p, g, d, ok = screen(f"{runs}/e5_pool{pool}/screen.npz")
        k = [(i, j) for i in range(len(p)) for j in range(len(g)) if g[j] > 0 and ok[i, j]]
        out[pool] = [(p[i], g[j]) for i, j in k], np.array([d[i, j] for i, j in k])
    with tarfile.open(os.path.join(root, "ot_depth_runs/review/r4b_r1b/r4b_r1b_results.tgz")) as t:
        p, g, d, _ = screen(io.BytesIO(t.extractfile("runs/r4b_gpt2_bary_H/screen.npz").read()))
    k = [(i, j) for i in range(len(p)) for j in range(len(g)) if g[j] > 0]
    out["H"] = [(p[i], g[j]) for i, j in k], np.array([d[i, j] for i, j in k])
    out["H, gamma = 0.1"] = [(i, 0.1) for i in p], d[:, g.index(0.1)]
    ours, theirs = ("barycenter", "naive", "copy_next"), ("otdus_released", "otdus_aligned")
    for name, folders in (("Llama, FineWeb-Edu", [f"fwe_sel_otdus/{a}" for a in theirs] + [f"fwe_sel_ours/{a}" for a in ours]),
                          ("Llama, H", [f"pile_H/{a}" for a in theirs + ours])):
        labels, x = [], []
        for a in folders:
            p, g, d, _ = screen(f"{runs}/r8/{a}/screen.npz")
            for i in range(len(p)):
                for j in range(len(g)):
                    if g[j] > 0:
                        labels.append((a.split("/")[1], p[i], g[j]))
                        x.append(d[i, j])
            if os.path.exists(f"{runs}/r8/{a}/refine.npz"):                  # the gates between grid points
                z = np.load(f"{runs}/r8/{a}/refine.npz")
                for key in (key for key in z.files if key.startswith("diffs_i")):
                    for j, v in enumerate(z["rgrid_i" + key[7:]]):
                        if v > 0 and round(float(v), 9) not in g:
                            labels.append((a.split("/")[1], int(key[7:]), round(float(v), 9)))
                            x.append(z[key][j].astype(float))
        out[name] = labels, np.array(x)
    return out


def t_values(x):
    n = x.shape[1]
    se = x.std(1, ddof=1) / math.sqrt(n)
    return x.mean(1) / se, se


def extremes(seed):
    """Minimum t (maximum t for the Llama families) over each family in CHUNK joint resamples."""
    n = 25
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=CHUNK) / n
    out = []
    for name, x in DATA.items():
        m = w @ x
        v = w @ (x * x) - m * m
        t = np.where(v > 1e-12, m / np.sqrt(np.maximum(v, 1e-12) / (n - 1)), 0)      # 0 if all draws are equal
        out.append((t.max(1) if name.startswith("Llama") else t.min(1)).astype(np.float32))
    return out


def main():
    global DATA
    root, total = sys.argv[1], int(float(sys.argv[2])) if len(sys.argv) > 2 else 10_000_000
    total = -(-total // CHUNK) * CHUNK
    fam = read_families(root)
    DATA = {}
    for name, (_, x) in fam.items():                                         # centred; t does not change with the scale
        assert x.shape[1] == 25, name
        c = x - x.mean(1, keepdims=True)
        DATA[name] = (c / c.std(1, keepdims=True)).T
    with multiprocessing.get_context("fork").Pool() as pool:
        parts = pool.map(extremes, np.random.SeedSequence(0).spawn(total // CHUNK), chunksize=5)
    ext = {name: np.sort(np.concatenate([p[k] for p in parts])) for k, name in enumerate(DATA)}
    print(f"{total:,} resamples")

    p = {}
    for name in ("A", "D", "E", "H", "H, gamma = 0.1"):
        t = t_values(fam[name][1])[0]
        p[name] = np.searchsorted(ext[name], t.astype(np.float32), side="right") / total
        q = np.sort(p[name])
        k = int((q < 0.05).sum())
        near = ", ".join(f"{v:.4f}" for v in q[max(k - 1, 0):k + 1])
        print(f"      {name}: {len(t)} grid points, min t {t.min():.2f}, p_global {q[0]:.5f}, {k} with p < 0.05; "
              f"the p next to 0.05: {near} (standard error {math.sqrt(0.0475 / total):.5f})")
    count = {name: int((v < 0.05).sum()) for name, v in p.items()}
    say("4.3, D.3, Table 8", "of 245 grid points on each of A, D and E, 12, none and 102 are significant",
        [len(p[x]) for x in "ADE"] == [245] * 3 and [count[x] for x in "ADE"] == [12, 0, 102])
    say("Table 8", "p_global: 0.045 on A, 0.238 on D, below 0.001 on E",
        f"{p['A'].min():.3f}" == "0.045" and f"{p['D'].min():.3f}" == "0.238" and p["E"].min() < 1e-3)
    kept = {x: [(lab, -v) for lab, v, q in zip(fam[x][0], fam[x][1].mean(1), p[x]) if q < 0.05] for x in "AE"}
    size = [v for x in "AE" for _, v in kept[x]]
    say("D.3", "on A two positions (16 and 17) at six gates; on E 16 positions",
        sorted({lab[0] for lab, _ in kept["A"]}) == [16, 17] and len({lab[1] for lab, _ in kept["A"]}) == 6
        and len(kept["A"]) == 12 and len({lab[0] for lab, _ in kept["E"]}) == 16)
    say("D.3", "their sizes: 4e-7 to 2.0e-3 nats; at gamma = 0.1 five of them on E exceed 1e-3",
        f"{min(size):.0e}" == "4e-07" and f"{max(size):.1e}" == "2.0e-03"
        and sum(lab[1] == 0.1 and v > 1e-3 for lab, v in kept["E"]) == 5)
    say("D.8", "GPT-2 Large on H: 13 of 35 positions at gamma = 0.1; 106 of 350 grid points, p_global 0.0004",
        count["H, gamma = 0.1"] == 13 and len(p["H, gamma = 0.1"]) == 35 and count["H"] == 106 and len(p["H"]) == 350
        and f"{p['H'].min():.4f}" == "0.0004")

    for name, folder, where, text, lowest in (
            ("Llama, FineWeb-Edu", "fwe_sel_ours/copy_next", "4.6, 5", "above -5.3e-4 nats and -0.0223% of L0", (-5.3e-4, -0.0223)),
            ("Llama, H", "pile_H/copy_next", "E", "above -0.027% of L0", (-math.inf, -0.027))):
        x = fam[name][1]
        with open(os.path.join(root, "ot_depth_runs/runs/r8", folder, "summary.json")) as f:
            base = json.load(f)["L0_sel"]
        c = float(np.quantile(ext[name], 0.95))
        low = (x.mean(1) - c * t_values(x)[1]).min()
        print(f"      {name}: {len(x)} grid points, critical value {c:.4f}, smallest bound {low:.3e} nats, {100 * low / base:.4f}% of L0")
        say(where, f"{name}: the simultaneous 95% bounds stay {text}", low > lowest[0] and 100 * low / base > lowest[1])
    print(f"{sum(statements)} of {len(statements)} statements hold")
    return int(not all(statements))


if __name__ == "__main__":
    sys.exit(main())
