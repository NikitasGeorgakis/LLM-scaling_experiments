#!/usr/bin/env python3
"""The corrections for multiplicity in the paper, with 10,000,000 resamples.

Each E5 family contains 35 positions x 7 fixed positive gates, irrespective of
the feasibility flags. In newer screens these flags can depend on observed losses.
Each R8 family contains 5 arms x 15 positions x 10 fixed positive gates on one pool.
The 90 additional FineWeb-Edu points depend on the observed batches and are outside these bounds.
Every resample draws the 25 batches with replacement, using the same indices for all grid points.
Each point's differences are centred and its standard error is computed again in each resample.
The adjusted p of a grid point is the fraction of resamples whose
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
    with np.load(f, allow_pickle=False) as z:
        return ([int(p) for p in z["positions"]], [round(float(g), 9) for g in z["gammas"]],
                z["diffs"].astype(float), z["feasible"].astype(bool))


def fixed_r8_family(runs, folders):
    """C.2: joint resampling uses matched batches and the original grid, before refinement."""
    gates = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.5, 1.0]
    labels, rows = [], []
    batches = None
    for folder in folders:
        path = os.path.join(runs, "r8", folder)
        with open(os.path.join(path, "summary.json")) as f:
            meta = json.load(f)
        arm = folder.split("/")[-1]
        current = (meta["pool_sha256"], meta["base_sel_losses"])
        if batches is None:
            batches = current
        if current != batches or len(current[1]) != 25 or meta["arm"] != arm:
            raise ValueError(f"Unmatched R8 arm or batches in {folder}")
        p, g, d, _ = screen(os.path.join(path, "screen.npz"))
        if sorted(p) != list(range(15)) or g != [0.0] + gates or d.shape != (15, 11, 25):
            raise ValueError(f"Unexpected fixed R8 grid in {folder}")
        # Keep all fixed positive gates regardless of feasibility or selection.
        for i, pos in enumerate(p):
            for j, gate in enumerate(gates, 1):
                labels.append((arm, pos, gate))
                rows.append(d[i, j])
    x = np.asarray(rows)
    if x.shape != (750, 25) or len(set(labels)) != 750 or not np.isfinite(x).all() or (x.std(1) == 0).any():
        raise ValueError("Expected 750 distinct R8 points with finite, nonconstant batch differences")
    return labels, x


def fixed_e5_family(path):
    """C.2 and D.3. Test all positive gates before selection or feasibility filtering."""
    p, g, d, _ = screen(path)
    grid = [0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
    if sorted(p) != list(range(35)) or g != grid or d.shape != (35, 8, 25):
        raise ValueError(f"Unexpected fixed E5 grid in {path}")
    labels = [(pos, gate) for pos in p for gate in g[1:]]
    x = d[:, 1:, :].reshape(245, 25)
    if not np.isfinite(x).all() or (x.std(1) == 0).any():
        raise ValueError(f"Expected finite, nonconstant E5 differences in {path}")
    return labels, x


def read_families(root):
    """name -> (labels [(position, gamma)], differences [grid point, batch])"""
    runs = os.path.join(root, "ot_depth_runs/runs")
    out = {}
    for pool in "ADE":
        out[pool] = fixed_e5_family(f"{runs}/e5_pool{pool}/screen.npz")
    with tarfile.open(os.path.join(root, "ot_depth_runs/review/r4b_r1b/r4b_r1b_results.tgz")) as t:
        p, g, d, _ = screen(io.BytesIO(t.extractfile("runs/r4b_gpt2_bary_H/screen.npz").read()))
    k = [(i, j) for i in range(len(p)) for j in range(len(g)) if g[j] > 0]
    out["H"] = [(p[i], g[j]) for i, j in k], np.array([d[i, j] for i, j in k])
    out["H, gamma = 0.1"] = [(i, 0.1) for i in p], d[:, g.index(0.1)]
    ours, theirs = ("barycenter", "naive", "copy_next"), ("otdus_released", "otdus_aligned")
    for name, folders in (("Llama, FineWeb-Edu", [f"fwe_sel_otdus/{a}" for a in theirs] + [f"fwe_sel_ours/{a}" for a in ours]),
                          ("Llama, H", [f"pile_H/{a}" for a in theirs + ours])):
        out[name] = fixed_r8_family(runs, folders)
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
        # Bound the temporary arrays without changing the stream of joint resamples.
        upper = name.startswith("Llama")
        values = np.empty(CHUNK, dtype=np.float64 if upper else np.float32)
        x2 = x * x
        for start in range(0, CHUNK, 2000):
            block = w[start:start + 2000]
            m = block @ x
            v = block @ x2 - m * m
            t = np.divide(m, np.sqrt(np.maximum(v, 0.) / (n - 1)),
                          out=np.zeros_like(m), where=v > 1e-12)
            values[start:start + len(block)] = t.max(1) if upper else t.min(1)
        out.append(values)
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
    say("4.3, D.3, Table 6", "of 245 grid points on each of A, D and E, 12, none and 102 are significant",
        [len(p[x]) for x in "ADE"] == [245] * 3 and [count[x] for x in "ADE"] == [12, 0, 102])
    say("Table 6", "p_global: 0.045 on A, 0.238 on D, below 0.001 on E",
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

    for name, folder in (("Llama, FineWeb-Edu", "fwe_sel_ours/copy_next"),
                         ("Llama, H", "pile_H/copy_next")):
        x = fam[name][1]
        with open(os.path.join(root, "ot_depth_runs/runs/r8", folder, "summary.json")) as f:
            base = json.load(f)["L0_sel"]
        c = float(np.quantile(ext[name], 0.95))
        lower = x.mean(1) - c * t_values(x)[1]
        low = lower.min()
        print(f"      {name}: {len(x)} fixed grid points, critical value {c:.4f}, "
              f"smallest bound {low:.3e} nats, {100 * low / base:.4f}% of L0")
        if name == "Llama, FineWeb-Edu":
            say("4.6, C.2", "FineWeb-Edu: c = 4.079, minimum lower bound -4.46e-4 nats, all 750 above -0.001",
                f"{c:.3f}" == "4.079" and f"{low:.2e}" == "-4.46e-04" and (lower > -0.001).sum() == 750)
        else:
            say("E", "Llama, H: all 750 simultaneous 95% bounds stay above -0.027% of L0",
                (100 * lower / base > -0.027).sum() == 750)
    print(f"{sum(statements)} of {len(statements)} statements hold")
    return int(not all(statements))


if __name__ == "__main__":
    sys.exit(main())
