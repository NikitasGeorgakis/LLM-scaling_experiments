#!/usr/bin/env python3
"""R10: which cells are already measured, and which ones the jobs measure.

A cell is (model, construction, position, gamma > 0) of the full grid, on the
selection pool of the model, 25 batches. The stored screens of Section 2 of
PLAN.md are read; every cell that they hold is never run again. r10_jobs.txt
lists the rest. CPU only, numpy only, run from ot_depth_runs/:

    python3 review/r10/coverage.py --stored-root runs            # check r10_jobs.txt
    python3 review/r10/coverage.py --stored-root runs --write-jobs

The check fails unless the stored cells and the jobs together give every cell
of the full grid at every position, and no cell twice. Where two stored screens
overlap, their mean loss changes must agree to 1e-5 nats.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))        # ot_depth_runs
JOBS = os.path.join(ROOT, "r10_jobs.txt")
FULL = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.5, 1.0]
ARMS = ("hard_ot", "barycenter")

# model tag -> key for otdepth, revision, selection pool, base loss of the
# stored screen on it (R2; R8 for Llama), number of positions
MODELS = {
    "gpt2-large": ("gpt2-large", "32b71b12589c2f8d625668d2335a01cac3249519",
                   "pools/pool_A.jsonl", "A", "3.0336740732192995", 35),
    "pythia-410m": ("pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
                    "pools/pool_A.jsonl", "A", "2.26720130443573", 23),
    "pythia-1b": ("pythia-1b", "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
                  "pools/pool_A.jsonl", "A", "2.1399822187423707", 15),
    "pythia-1.4b": ("pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
                    "pools/pool_A.jsonl", "A", "2.0643902111053465", 23),
    "pythia-2.8b": ("pythia-2.8b", "2a259cdd96a4beb1cdf467512e3904197345f6a9",
                    "pools/pool_A.jsonl", "A", "1.972103796005249", 31),
    "llama-3.2-1b": ("meta-llama/Llama-3.2-1B",
                     "4e20de362430cd3b72f300e6b0f18e50e7166e08",
                     "pools_r8/L_sel.jsonl", "fwe_sel", "2.3783818244934083", 15),
}
# stored screens of the same model, pool and batches (PLAN.md, Section 2)
SOURCES = {
    ("gpt2-large", "hard_ot"): ["e3_hard_ot", "r2_e3_hard_ot", "r5:hard_ot"],
    ("gpt2-large", "barycenter"): ["e5_poolA", "r2_e5_poolA", "r5:barycenter"],
    ("pythia-410m", "barycenter"): ["r3_prereg410m_step143000", "e2_pythia-410m",
                                    "r2_e2_pythia-410m"],
    ("pythia-1b", "barycenter"): ["e2_pythia-1b", "r2_e2_pythia-1b"],
    ("pythia-1.4b", "barycenter"): ["e2_pythia-1.4b", "r2_e2_pythia-1.4b"],
    ("pythia-2.8b", "barycenter"): ["e2_pythia-2.8b", "r2_e2_pythia-2.8b"],
    ("llama-3.2-1b", "barycenter"): ["r8/fwe_sel_ours/barycenter"],
}
POOL_SHA = {"pools/pool_A.jsonl": ("f252518f", "3f0e3eb9"),   # E3: original A,
            "pools_r8/L_sel.jsonl": ("9484d0e4",)}             # same batches
# time limit of a job: about twice the time of the stored screens
SEC_PER_POS = {"gpt2-large": 143, "pythia-410m": 64, "pythia-1b": 122,
               "pythia-1.4b": 171, "pythia-2.8b": 334, "llama-3.2-1b": 169}
LAP_SEC = {"gpt2-large": 6, "pythia-410m": 4, "pythia-1b": 20,
           "pythia-1.4b": 20, "pythia-2.8b": 44, "llama-3.2-1b": 20}


def gkey(g):
    return round(float(g), 6)


def find_dir(roots, name):
    for r in roots:
        hits = sorted(glob.glob(os.path.join(r, "**", name), recursive=True))
        hits = [h for h in hits if os.path.isdir(h)]
        if hits:
            return hits[0]
    return None


def load_source(roots, name):
    """-> dict(cells={(i, g): mean dL}, L0, pool_sha, n_batches, path)."""
    if name.startswith("r5:"):
        c = name.split(":")[1]
        d = find_dir(roots, "r5_locked_gpt2")
        if d is None:
            return None
        R = json.load(open(os.path.join(d, f"records_{c}.json")))
        D = np.load(os.path.join(d, f"diffs_{c}.npy"))
        cells = {}
        for k, g in enumerate(R["grid"]):
            if g > 0:
                cells[(int(R["i"]), gkey(g))] = float(D[k].mean())
        return dict(cells=cells, L0=R["records"]["0.0"]["loss"],
                    pool_sha=R["pool_sha256"], n_batches=D.shape[1], path=d)
    d = find_dir(roots, name)
    if d is None or not os.path.exists(os.path.join(d, "screen.npz")):
        return None
    S = json.load(open(os.path.join(d, "summary.json")))
    z = np.load(os.path.join(d, "screen.npz"))
    cells = {}
    for pi, i in enumerate(z["positions"]):
        for gi, g in enumerate(z["gammas"]):
            if g > 0:
                cells[(int(i), gkey(g))] = float(z["diffs"][pi, gi].mean())
    return dict(cells=cells, L0=S["L0_sel"], pool_sha=S["pool_sha256"],
                n_batches=z["diffs"].shape[2], path=d)


def stored_cells(roots):
    out, problems = {}, []
    for (m, arm), names in SOURCES.items():
        have = {}
        for n in names:
            s = load_source(roots, n)
            if s is None:
                problems.append(f"{m} {arm}: stored screen {n} not found")
                continue
            if not s["pool_sha"].startswith(POOL_SHA[MODELS[m][2]]):
                problems.append(f"{m} {arm}: {n} is on another pool")
            if s["n_batches"] != 25:
                problems.append(f"{m} {arm}: {n} has {s['n_batches']} batches")
            if abs(s["L0"] - float(MODELS[m][4])) > 1e-5:
                problems.append(f"{m} {arm}: {n} has another base loss")
            for c, v in s["cells"].items():
                if c in have and abs(have[c][0] - v) > 1e-5:
                    problems.append(f"{m} {arm}: {n} and {have[c][1]} differ "
                                    f"at {c} by {abs(have[c][0] - v):.1e}")
                have.setdefault(c, (v, n))
        out[(m, arm)] = have
    return out, problems


def all_cells(m):
    return {(i, gkey(g)) for i in range(MODELS[m][5]) for g in FULL}


def read_jobs():
    jobs = []
    for line in open(JOBS):
        f = line.split()
        if not f or f[0].startswith("#"):
            continue
        tag, mk, rev, pool, ptag, L0, arm, pos, gam, mins = f
        m = next(k for k, v in MODELS.items() if v[0] == mk)
        P = range(MODELS[m][5]) if pos == "all" else [int(x) for x in pos.split(",")]
        G = FULL if gam == "full" else [float(x) for x in gam.split(",")]
        jobs.append(dict(tag=tag, m=m, arm=arm, cells={(i, gkey(g)) for i in P for g in G},
                         line=f))
    return jobs


def write_jobs(stored):
    lines = ["# R10 (review/r10/PLAN.md): the cells that no stored screen holds,",
             "# written by review/r10/coverage.py --write-jobs. One job per line:",
             "#   TAG MODEL REVISION SEL_POOL SEL_TAG L0 ARM POSITIONS GAMMAS MINUTES",
             "# POSITIONS: 'all' or a list; GAMMAS: 'full' (the full grid) or a list.",
             "# L0: base loss of the stored screen on SEL_POOL (checked by the job)."]
    for m, (mk, rev, pool, ptag, L0, npos) in MODELS.items():
        for arm in ARMS:
            have = set(stored.get((m, arm), {}))
            miss = sorted(all_cells(m) - have)
            groups = {}
            for i in range(npos):
                gs = tuple(sorted(g for (j, g) in miss if j == i))
                if gs:
                    groups.setdefault(gs, []).append(i)
            for k, (gs, P) in enumerate(sorted(groups.items(), key=lambda x: -len(x[0]))):
                tag = f"{m}_{arm}" + (f"_{k}" if len(groups) > 1 else "")
                pos = "all" if len(P) == npos else ",".join(map(str, P))
                gam = "full" if list(gs) == [gkey(g) for g in FULL] else \
                    ",".join(f"{g:g}" for g in gs)
                frac = (len(gs) + 1.2) / 11.2      # gammas + timing, per position
                sec = len(P) * (SEC_PER_POS[m] * frac
                                + (LAP_SEC[m] if arm == "hard_ot" else 0)) + 300
                mins = max(30, int(-(-2 * sec // 900)) * 15)   # x2, 15-min steps
                lines.append(" ".join([tag, mk, rev, pool, ptag, L0, arm, pos, gam,
                                       str(mins)]))
    open(JOBS, "w").write("\n".join(lines) + "\n")
    print(f"wrote {JOBS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-root", action="append", required=True,
                    help="directory with the stored runs (repeatable)")
    ap.add_argument("--write-jobs", action="store_true")
    a = ap.parse_args()
    stored, problems = stored_cells(a.stored_root)
    if a.write_jobs:
        if problems:
            sys.exit("not written:\n  " + "\n  ".join(problems))
        write_jobs(stored)
    jobs = read_jobs()
    print(f"{'model':13s} {'arm':10s} {'cells':>5s} {'stored':>6s} {'jobs':>5s}")
    tot_job = 0
    for m in MODELS:
        for arm in ARMS:
            have = set(stored.get((m, arm), {}))
            planned = set()
            for j in jobs:
                if j["m"] == m and j["arm"] == arm:
                    dup = planned & j["cells"]
                    if dup:
                        problems.append(f"{m} {arm}: cells in two jobs, e.g. {min(dup)}")
                    planned |= j["cells"]
            allc = all_cells(m)
            if planned & have:
                problems.append(f"{m} {arm}: {len(planned & have)} cells are stored "
                                f"and in a job, e.g. {min(planned & have)}")
            if allc - have - planned:
                problems.append(f"{m} {arm}: {len(allc - have - planned)} cells "
                                f"missing, e.g. {min(allc - have - planned)}")
            if planned - allc:
                problems.append(f"{m} {arm}: job cells outside the grid")
            tot_job += len(planned)
            print(f"{m:13s} {arm:10s} {len(allc):5d} {len(have & allc):6d} "
                  f"{len(planned):5d}")
    print(f"cells run by the jobs: {tot_job}")
    if problems:
        print("COVERAGE FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("COVERAGE OK: every cell of the full grid once, stored or in a job")


if __name__ == "__main__":
    main()
