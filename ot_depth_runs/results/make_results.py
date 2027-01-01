#!/usr/bin/env python3
"""One table per screen: loss change, KL, drift, C_eff and J at every grid point with gamma > 0.

The stored records of the screens (runs/, review/r1/runs/ and the archives under review/) give dL, KL
and D_rep. C_eff is the value of the model in ceff.csv, which this script computes from the latency
files, and J follows:

    J = dL/L0 + 0.1 KL/0.05 + 0.05 D_rep/0.05 + 0.05 C_eff/0.1 + 0.01 gamma^2          (J = 0 at gamma = 0)
    C_eff = 0.75 x (the block's share of the parameters of the expanded model)
          + 0.25 x (latency of one block, relative to the model without it)

A grid point is feasible if dL <= 0, KL <= 0.05, D_rep <= 0.05 and C_eff <= 0.1. The gate of a position is
the feasible gamma with the smallest J (0 included, ties to the smallest gamma), kept if dL < -1e-3 nats.

Outputs (this directory):
  ceff.csv              one row per model; read by the analysis scripts through ceff.py
  <experiment>/*.csv    one file per screen
  summary.csv           one row per screen: gates kept, smallest J, smallest shortfall
  constructions.csv     the ten screens that hold every construction: best cell of each, smallest shortfall
  confirmation.csv      the cells evaluated once on a confirmation pool (R1b, R8, R14)
  pairs.csv             the best cells of two constructions on the same batches of the confirmation pool (R14)
  ten_screens.md        the same comparison as tables
  R9/*.csv              the barycenter with the units renumbered; KL and D_rep on every batch

The small-gate screens (E2-E5, E7, T) stored dL and the KL/drift check of each grid point but not KL and D_rep;
their tables give the lower bound of J without these two terms, which are non-negative.

For each R14 selection, use the run recorded in r14_cells.json for both the mean and its interval.
Intervals: 95% percentile bootstrap over the batches, 10,000 resamples, seed 0; those of confirmation.csv and
pairs.csv for the loss change are the ones the jobs stored. For the break-even multiplier (the factor on the
C_eff term of J at which J = 0) dL and L0 are resampled together, with KL and D_rep held fixed.

Usage: python3 -I make_results.py [--root OT_DEPTH_RUNS] [--out DIR] [--check]
Reads stored results only; no model is evaluated. Needs numpy."""
import argparse
import csv
import glob
import io
import json
import os
import re
import sys
import tarfile

import numpy as np

EPS_KL = EPS_REP = 0.05
EPS_EFF = 0.10
DELTA = 1e-3
MODELS = ["gpt2-large", "pythia-410m", "pythia-1b", "pythia-1.4b", "pythia-2.8b", "Llama-3.2-1B"]


def key(model):
    return model.split("/")[-1]


# ---------------------------------------------------------------- stored files, archives included
class Store:
    """Files under ot_depth_runs/, with the members of the result archives as if unpacked in place."""

    def __init__(self, root):
        self.root = root
        self.tars = {}

    def _tar(self, rel):
        if rel not in self.tars:
            t = tarfile.open(os.path.join(self.root, rel))
            self.tars[rel] = (t, {m.name.lstrip("./"): m for m in t.getmembers() if m.isfile()})
        return self.tars[rel]

    def read(self, src):
        """src: 'path' or 'archive.tgz:member'."""
        if ":" in src:
            rel, name = src.split(":")
            t, members = self._tar(rel)
            return t.extractfile(members[name]).read()
        with open(os.path.join(self.root, src), "rb") as f:
            return f.read()

    def json(self, src):
        return json.loads(self.read(src))

    def npz(self, src):
        return np.load(io.BytesIO(self.read(src)), allow_pickle=False)

    def has(self, src):
        if ":" in src:
            rel, name = src.split(":")
            return name in self._tar(rel)[1]
        return os.path.exists(os.path.join(self.root, src))

    def find(self, pattern):
        """pattern: a glob, or 'archive.tgz:regular expression'."""
        if ":" in pattern:
            rel, rx = pattern.split(":", 1)
            return [f"{rel}:{n}" for n in sorted(self._tar(rel)[1]) if re.fullmatch(rx, n)]
        return [os.path.relpath(p, self.root) for p in sorted(glob.glob(os.path.join(self.root, pattern)))]


# ---------------------------------------------------------------- C_eff
def ceff_table(st):
    """model -> dict(param_frac, latency, C_eff, source); the mean where a model was timed twice."""
    got = {}
    for src in (st.find(r"review/r2/r2_results.tgz:runs/r2_latency/.*\.json")
                + st.find("runs/latency_extra/*.json")):
        d = st.json(src)
        got.setdefault(key(d["model"]), []).append(
            (d["param_frac"], d["lat_frac_vs_base"], f"{d['construction']} at {d['position']}", src))
    out = {}
    for m, v in got.items():
        pf, lat = v[0][0], float(np.mean([x[1] for x in v]))
        assert all(x[0] == pf for x in v), m
        out[m] = dict(param_frac=pf, latency=lat, C_eff=0.75 * pf + 0.25 * lat,
                      timed="; ".join(x[2] for x in v), source="; ".join(x[3] for x in v))
    return out


# ---------------------------------------------------------------- J and the rule
def price(ceff, g):
    return 0.05 * ceff / EPS_EFF + 0.01 * g * g


def J_of(r, L0, ceff):
    return r["dL_raw"] / L0 + 0.1 * r["KL"] / EPS_KL + 0.05 * r["rep"] / EPS_REP + price(ceff, r["gamma"])


def feasible(r, ceff):
    return bool(r["dL_raw"] <= 0 and r["KL"] <= EPS_KL and r["rep"] <= EPS_REP and ceff <= EPS_EFF)


def resamples(n, draws=10000, seed=0):
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def gate(points):
    """points: (gamma, J, dL, feasible) of one position, gamma > 0."""
    best = (0.0, 0.0, 0.0)                              # J, gamma, dL at gamma = 0
    for g, j, d, ok in points:
        if ok and (j, g) < best[:2]:
            best = (j, g, d)
    return best[1] if best[1] > 0 and best[2] < -DELTA else 0.0


# ---------------------------------------------------------------- the screens
def full_points(s):
    """(position, gamma, source, record) of a full-grid screen, each (position, gamma > 0) once."""
    out = {}
    for p, recs in s["records"].items():
        for r in recs.values():
            if r["gamma"] > 0:
                out[(int(p), round(r["gamma"], 12))] = ("grid", r)
    extra = []
    if s.get("refine_records"):
        extra.append((int(s["refined"]["i"]), s["refine_records"]))
    extra += [(int(p), b["records"]) for p, b in (s.get("refine") or {}).items()]
    for p, recs in extra:
        for r in recs.values():
            if r["gamma"] > 0:
                out.setdefault((p, round(r["gamma"], 12)), ("refine", r))
    return [(p, g, src, r) for (p, g), (src, r) in sorted(out.items())]


FULL = [("R1", "review/r1/runs/r1_*/summary.json"),
        ("R2", r"review/r2/r2_results.tgz:runs/r2_(?!latency)[^/]*/summary\.json"),
        ("R3", r"review/r345/r345_results.tgz:runs/r3_[^/]*/summary\.json"),
        ("R4", r"review/r345/r345_results.tgz:runs/r4_[^/]*/summary\.json"),
        ("R4b", r"review/r4b_r1b/r4b_r1b_results.tgz:runs/r4b_[^/]*/summary\.json"),
        ("R8", "runs/r8/*/*/summary.json")]
LATER = ["R10", "R11", "R12", "R13"]
FIRST = [("E2", "runs/e2_*"), ("E3", "runs/e3_*"), ("E4", "runs/e4_step*"), ("E5", "runs/e5_pool*"),
         ("E7", "runs/e7_*"), ("T", "runs/prereg410m_step*")]

# the ten screens on which every construction was evaluated: (name, model, selection pool)
TEN = [("gpt2-large_A", "gpt2-large", "pool_A"), ("gpt2-large_D", "gpt2-large", "D_sel"),
       ("gpt2-large_E", "gpt2-large", "E_sel"), ("gpt2-large_H", "gpt2-large", "H_sel"),
       ("pythia-410m_A", "pythia-410m", "pool_A"), ("pythia-1b_A", "pythia-1b", "pool_A"),
       ("pythia-1.4b_A", "pythia-1.4b", "pool_A"), ("pythia-2.8b_A", "pythia-2.8b", "pool_A"),
       ("llama-3.2-1b_FWE", "Llama-3.2-1B", "L_sel"), ("llama-3.2-1b_H", "Llama-3.2-1B", "H_sel")]
CONSTRUCTIONS = ["hard_ot", "barycenter", "naive", "copy_next", "otdus_released", "otdus_aligned"]
GRID = [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.2, 0.5, 1.0]


def pool_name(p):
    return os.path.basename(p or "").replace(".jsonl", "")


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return f"{v:.6g}" if isinstance(v, (float, np.floating)) else v


def write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows([[fmt(v) for v in r] for r in rows])


HEAD = ["position", "gamma", "grid", "dL", "dL_pct_of_L0", "KL", "D_rep", "C_eff", "J", "feasible"]
CONFIRMATION = ["experiment", "screen", "model", "construction", "pool", "position", "gamma", "L0", "dL", "ci_lo", "ci_hi",
                "dL_pct_of_L0", "KL", "D_rep", "C_eff", "J", "shortfall", "break_even_multiplier", "multiplier_ci_lo",
                "multiplier_ci_hi", "source"]
PAIRS = ["screen", "pool", "first", "second", "mean", "ci_lo", "ci_hi", "pct_of_L0", "differs"]
SUMMARY = ["experiment", "screen", "model", "revision", "construction", "pool", "positions", "points", "L0", "C_eff",
           "gates_kept", "min_J", "min_J_is", "at_position", "at_gamma", "min_shortfall", "sf_position", "sf_gamma",
           "source"]


class Results:
    """Writes one table per screen into out and collects the rows of summary.csv."""

    def __init__(self, st, C, out):
        self.st, self.C, self.out = st, C, out
        self.summary, self.above, self.flags = [], 0, 0
        self.points = {}                                # (model, pool, construction) -> grid points, final weights

    def ceff(self, model):
        return self.C[key(model)]["C_eff"]

    def write(self, name, header, rows):
        write(os.path.join(self.out, name), header, rows)

    def add(self, exp, name, s, construction, L0, pts, bound, src):
        """pts: (position, gamma, dL, J or its lower bound, feasible) of every grid point of the screen."""
        if not re.fullmatch(r"step(?!143000).*", s.get("revision") or "main"):
            self.points.setdefault((key(s["model"]), pool_name(s["pool"]), construction), []).append((bound, L0, pts, src))
        ce, by = self.ceff(s["model"]), {}
        for p, g, d, j, ok in pts:
            by.setdefault(p, []).append((g, j, d, ok))
        feas = [x for x in pts if x[4]]
        best = min(feas, key=lambda x: (x[3], x[1])) if feas else None
        short = [((j - d / L0) / (-d / L0), p, g) for p, g, d, j, _ in feas if d < 0]
        short = min(short) if short and not bound else None
        self.above += sum(-d / L0 > price(ce, g) for _, g, d, _, _ in pts)
        self.summary.append(
            [exp, name, key(s["model"]), s.get("revision") or "main", construction, pool_name(s["pool"]), len(by),
             len(pts), L0, ce, sum(gate(v) > 0 for v in by.values())]
            + ([best[3], "lower bound" if bound else "exact", best[0], best[1]] if best else [""] * 4)
            + (list(short) if short else [""] * 3) + [src])

    def first_screens(self):
        """E2-E5, E7 and T: dL per batch and the KL/drift check of each grid point."""
        for exp, pattern in FIRST:
            for src in self.st.find(pattern + "/screen.npz"):
                d = os.path.dirname(src)
                s, z = self.st.json(f"{d}/summary.json"), self.st.npz(src)
                L0, ce, dL = s["L0_sel"], self.ceff(s["model"]), z["diffs"].mean(-1)
                rows, pts = [], []
                for pi, p in enumerate(z["positions"]):
                    for gi, g in enumerate(z["gammas"]):
                        if g <= 0:
                            continue
                        dl, g = float(dL[pi, gi]), float(g)
                        low, ok = dl / L0 + price(ce, g), bool(z["feasible"][pi, gi]) and dl <= 0
                        rows.append([int(p), g, dl, 100 * dl / L0, ce, low, ok])
                        pts.append((int(p), g, dl, low, ok))
                name = os.path.basename(d)
                self.write(f"{exp}/{name}.csv",
                           ["position", "gamma", "dL", "dL_pct_of_L0", "C_eff", "J_lower_bound", "feasible"], rows)
                self.add(exp, name, s, s["construction"], L0, pts, True, d + "/")

    def full(self, exp, name, s, construction, L0, points, src):
        """A screen with KL and D_rep at every grid point. points: (position, gamma, grid, record)."""
        ce, rows, pts = self.ceff(s["model"]), [], []
        for p, g, grid, r in points:
            j, ok = J_of(r, L0, ce), feasible(r, ce)
            self.flags += ok != r["feasible"]
            rows.append([p, g, grid, r["dL_raw"], 100 * r["dL_raw"] / L0, r["KL"], r["rep"], ce, j, ok])
            pts.append((p, g, r["dL_raw"], j, ok))
        self.write(f"{exp}/{name}.csv", HEAD, rows)
        self.add(exp, name, s, construction, L0, pts, False, src)

    def full_screens(self):
        for exp, pattern in FULL:
            for src in self.st.find(pattern):
                s = self.st.json(src)
                parts = os.path.dirname(src.split(":")[-1]).split("/")
                name = "_".join(parts[-2:]) if exp == "R8" else parts[-1]
                self.full(exp, name, s, s["construction"] or s.get("arm"), s["L0_sel"], full_points(s), src)

    def later_screens(self):
        """R10-R13: the grid points that the ten screens still lacked. The two stages of a job are one screen."""
        for exp in LATER:
            x, jobs = exp.lower(), {}
            for src in self.st.find(rf"review/{x}/{x}_results.tgz:runs/{x}/[^/]+/(?:stage2/)?[^/]+/summary\.json"):
                jobs.setdefault(src.split(f":runs/{x}/")[1].split("/")[0], []).append(src)
            for name, srcs in jobs.items():
                S = [self.st.json(src) for src in srcs]
                assert len({(s["model"], s["pool_sha256"], s["arm"], s["L0_sel"]) for s in S}) == 1, name
                pts = sorted((q for s in S for q in full_points(s)), key=lambda q: q[:2])
                assert len({q[:2] for q in pts}) == len(pts), name
                self.full(exp, name, S[0], S[0]["arm"], S[0]["L0_sel"], pts, "; ".join(srcs))

    def constructions(self):
        """The ten screens with every construction, over all stored runs of a (model, pool, construction).
        Best cell: the largest loss reduction on the grid within the KL and drift tolerances, ties to the
        smaller gamma, then to the smaller position. Gates between grid points are left out."""
        jobs = self.st.json("r14_cells.json")["jobs"]
        locked = {}
        for job in jobs.values():
            for cell in job["cells"]:
                k = (cell["screen"], cell["arm"])
                if k in locked:
                    raise ValueError(f"Duplicate R14 selection: {k}")
                locked[k] = cell
        rows, self.best, self.selection_batches = [], {}, {}
        for name, model, pool in TEN:
            for c in CONSTRUCTIONS:
                runs = self.points.get((model, pool, c))
                if not runs:
                    continue
                cells = {}
                for bound, L0, pts, _ in sorted(runs, key=lambda r: r[0]):    # runs with KL and D_rep first
                    for p, g, d, j, ok in pts:
                        if min(abs(g - x) for x in GRID) > 1e-9:
                            continue
                        old = cells.setdefault((p, g), (d, L0, None if bound else j, ok))
                        assert abs(old[0] - d) < 1e-6 and abs(old[1] - L0) < 1e-6, (name, c, p, g)
                feas = [(d, g, p) for (p, g), (d, _, _, ok) in cells.items() if ok]
                # Check the grid search independently, then use the exact run locked before confirmation.
                grid_mean, g, p = min(feas)
                cell = locked.pop((name, c))
                if (p, g) != (cell["i"], cell["gamma"]):
                    raise ValueError(f"Selection disagrees with R14: {name}, {c}")
                x, L0 = self.locked_selection(cell, runs)
                d = float(x.mean())
                if abs(d - grid_mean) >= 1e-6:
                    raise ValueError(f"Repeated grid point disagrees with R14: {name}, {c}")
                self.selection_batches[name, c] = x
                short = min(((j - d1 / L1) / (-d1 / L1), p1, g1) for (p1, g1), (d1, L1, j, ok) in cells.items()
                            if ok and d1 < 0 and j is not None)
                ci = interval(x[resamples(len(x))].mean(1))
                self.best[(name, c)] = (p, g, 100 * d / L0, ci)
                rows.append([name, model, pool, c, len({x[0] for x in cells}), len(cells), p, g, d, *ci, 100 * d / L0,
                             *short])
        if locked:
            raise ValueError(f"Missing R14 selections: {sorted(locked)}")
        self.write("constructions.csv",
                   ["screen", "model", "pool", "construction", "positions", "points", "best_position", "best_gamma", "dL",
                    "ci_lo", "ci_hi", "dL_pct_of_L0", "min_shortfall", "sf_position", "sf_gamma"], rows)

    def locked_selection(self, cell, runs):
        """Load just the recorded run, even when earlier screens tested the same position and gate."""
        # R10-R13 use labels like r12:job/stage2/naive. The archive member uses slashes.
        source = cell["source"]
        suffix = "runs/" + source.replace(":", "/") + "/summary.json"
        matches = [src for _, _, _, paths in runs for src in paths.split("; ") if src.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one R14 source for {source}, found {len(matches)}")
        path = matches[0]
        summary = self.st.json(path)
        if summary["pool_sha256"] != cell["selection_pool_sha256"]:
            raise ValueError(f"Selection pool differs from R14 for {source}")
        with self.st.npz(path.removesuffix("summary.json") + "screen.npz") as z:
            i = np.flatnonzero(z["positions"] == cell["i"])
            k = np.flatnonzero(np.abs(z["gammas"] - cell["gamma"]) < 1e-9)
            if len(i) != 1 or len(k) != 1:
                raise ValueError(f"Expected one position and gate in {source}")
            x = z["diffs"][i[0], k[0]].astype(float)
        if x.shape != (25,) or not np.isfinite(x).all() or abs(x.mean() - cell["dL_sel"]) > 1e-12:
            raise ValueError(f"Selection batches disagree with the locked R14 mean for {source}")
        return x, summary["L0_sel"]

    def r5(self):
        """Four constructions at one position, one record file each."""
        for src in self.st.find(r"review/r345/r345_results.tgz:runs/r5_locked_gpt2/records_.*\.json"):
            s = self.st.json(src)
            s["model"] = s["model_key"]
            pts = sorted((r["gamma"], r) for r in s["records"].values() if r["gamma"] > 0)
            self.full("R5", f"r5_{s['construction']}", s, s["construction"], s["records"]["0.0"]["loss"],
                      [(s["i"], g, "grid", r) for g, r in pts], src)

    def confirmation(self):
        """Single evaluations on a confirmation pool: R1b, the loss-only cells of R8, the best cells of R14."""
        cells = []
        src = "review/r4b_r1b/r4b_r1b_results.tgz:runs/r1b_final/final.json"
        f = self.st.json(src)
        for r in f["results"]:
            z = self.st.npz("runs/r9/r1b_kl/C_r1b_per_batch.npz")               # the same evaluation, batch by batch
            assert abs(z["base"].mean() - f["L0"]) < 1e-9 and abs((z["loss"][0] - z["base"]).mean() - r["dL"]) < 1e-9
            cells.append(["R1b", "", f["model"], r["candidate"], f["pool"], r["i"], f["L0"], r["dL"],
                          [r["ci_lo"], r["ci_hi"]], r, src, z["base"], z["loss"][0] - z["base"]])
        src = "runs/r8/fwe_conf/oos.json"
        f, z = self.st.json(src), self.st.npz("runs/r8/fwe_conf/oos_per_batch.npz")
        for arm, v in f["arms"].items():
            r = v["lossonly"]
            cells.append(["R8", "llama-3.2-1b_FWE", "Llama-3.2-1B", arm, f["pool"], r["i"], f["L0_conf"], r["dL_conf"],
                          r["ci"], r, src, z["base"], z[f"{arm}__lossonly"]])
        order = {(n, c): i for i, (n, c) in enumerate((n, c) for n, _, _ in TEN for c in CONSTRUCTIONS)}
        r14, pairs = [], []
        for src in self.st.find(r"review/r14/r14_results.tgz:runs/r14/[^/]+/oos\.json"):
            f, z = self.st.json(src), self.st.npz(src.replace("oos.json", "oos_per_batch.npz"))
            for q in f["pairs"]:
                pairs.append([q["screen"], pool_name(f["pool"]), q["first"], q["second"], q["mean"], *q["ci"],
                              100 * q["mean"] / f["L0_conf"],
                              not q["ci"][0] <= 0 <= q["ci"][1] and abs(q["mean"]) >= DELTA])
            for r in f["cells"]:
                assert self.best[(r["screen"], r["arm"])][:2] == (r["i"], r["gamma"]), (r["screen"], r["arm"])
                r14.append(["R14", r["screen"], f["model"], r["arm"], f["pool"], r["i"], f["L0_conf"], r["dL_conf"],
                            r["ci"], r, src, z["base"], z[f"{r['screen']}__{r['arm']}"]])
        cells += sorted(r14, key=lambda c: order[(c[1], c[3])])
        rows, self.m_draws = [], {}
        for exp, screen, model, construction, pool, p, L0, dL, ci, r, src, base, x in cells:
            ce, d = self.ceff(model), dL / L0
            j = J_of(dict(r, dL_raw=dL), L0, ce)
            multiplier = 1 - j / (0.05 * ce / EPS_EFF)
            assert abs(base.mean() - L0) < 1e-9 and abs(x.mean() - dL) < 1e-9, (exp, screen, construction)
            i = resamples(len(x))
            m = multiplier + (d - x[i].mean(1) / base[i].mean(1)) / (0.05 * ce / EPS_EFF)
            m_ci = interval(m)
            self.m_draws[(exp, screen, construction)] = m
            rows.append([exp, screen, key(model), construction, pool_name(pool), p, r["gamma"], L0, dL, *ci, 100 * d,
                         r["KL"], r["rep"], ce, j, (j - d) / -d if d < 0 else "", multiplier, *m_ci, src])
        self.write("confirmation.csv", CONFIRMATION, rows)
        order = {n: i for i, (n, _, _) in enumerate(TEN)}
        pairs.sort(key=lambda q: (order[q[0]], CONSTRUCTIONS.index(q[2]), CONSTRUCTIONS.index(q[3])))
        self.write("pairs.csv", PAIRS, pairs)
        confirmed = [dict(zip(CONFIRMATION, r)) for r in rows]
        self.ten_screens([r for r in confirmed if r["experiment"] == "R14"], [dict(zip(PAIRS, q)) for q in pairs])
        return confirmed

    def ten_screens(self, confirmed, pairs):
        """The comparison of the constructions as Markdown tables: loss reduction in percent of L0."""
        def num(x):
            return f"{x:.{next((d for d, low in ((2, 0.1), (3, 0.01), (4, 0.001)) if abs(x) >= low), 5)}f}"

        def cell(pct, ci, at=None):
            return num(-pct) + ("&dagger;" if ci[0] <= 0 <= ci[1] else "") + (f" ({at[0]}, {at[1]:g})" if at else "")

        def table(head, rows):
            return ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + rows] + [""]

        conf = {(r["screen"], r["construction"]): r for r in confirmed}
        inside = {k: cell(v[2], v[3], v[:2]) for k, v in self.best.items()}
        outside = {k: cell(r["dL_pct_of_L0"], (r["ci_lo"], r["ci_hi"])) for k, r in conf.items()}
        pool = {r["screen"]: r["pool"] for r in confirmed}
        L = ["# Ten screens, every construction", "",
             "Written by `make_results.py`. Every number is the loss reduction in percent of the base loss (a negative "
             "number is a loss increase). In sample: the largest reduction over all positions and gates within the KL "
             "and drift tolerances, with its (position, gamma). Confirmation: the same cell, evaluated once on another "
             "pool. &dagger;: the 95% interval includes zero. No cell is retained: J > 0 in all of them.", "",
             "## The two computations of the barycenter", ""]
        L += table(["screen", "confirmation pool", "exact, in sample", "exact, confirmation", "Sinkhorn, in sample",
                    "Sinkhorn, confirmation"],
                   [[n, pool[n]] + [t[(n, c)] for c in ("hard_ot", "barycenter") for t in (inside, outside)]
                    for n, _, _ in TEN])
        L += ["## The constructions", "",
              "Matched: the better in sample of the two barycenters. OT-DUS: the better in sample of its two "
              "variants.", ""]
        groups = [("hard_ot", "barycenter"), ("naive",), ("copy_next",), ("otdus_released", "otdus_aligned")]
        rows = []
        for n, _, _ in TEN:
            pick = [min((k for k in ((n, c) for c in g) if k in self.best), key=lambda k: self.best[k][2], default=None)
                    for g in groups]
            rows.append([n] + [t[k] if k else "--" for t in (inside, outside) for k in pick])
        names = ["matched", "naive", "copy_next", "OT-DUS"]
        L += table(["screen"] + [f"{c}, in sample" for c in names] + [f"{c}, confirmation" for c in names], rows)
        L += ["## The best cell of every construction on the confirmation pool", ""]
        rows = []
        for r in confirmed:
            k = (r["screen"], r["construction"])
            rows.append([r["screen"], r["construction"], f"({r['position']}, {r['gamma']:g})", inside[k].split(" (")[0],
                         f"{num(-r['dL_pct_of_L0'])} [{num(-100 * r['ci_hi'] / r['L0'])}, {num(-100 * r['ci_lo'] / r['L0'])}]",
                         f"{r['J']:+.4f}", f"{r['shortfall']:,.{0 if r['shortfall'] >= 100 else 1}f}x" if r["shortfall"] != "" else "--"])
        L += table(["screen", "construction", "cell", "in sample", "confirmation [95% interval]", "J", "shortfall"], rows)
        lower, higher = (sum(f(r) for r in confirmed) for f in (lambda r: r["ci_hi"] < 0, lambda r: r["ci_lo"] > 0))
        smaller = sum(r["dL_pct_of_L0"] > self.best[(r["screen"], r["construction"])][2] for r in confirmed)
        L += [f"Of the {len(confirmed)} cells, {lower} lower the loss on the confirmation pool (interval below zero), "
              f"{higher} raise it and {len(confirmed) - lower - higher} have an interval that includes zero; {smaller} "
              f"are smaller than in sample. J lies between {min(r['J'] for r in confirmed):+.4f} and "
              f"{max(r['J'] for r in confirmed):+.4f}.", "",
              "## Pairs of best cells that differ", "",
              "Paired on the same batches of the confirmation pool. A pair meets the criterion if its paired 95% "
              "confidence interval excludes zero and the absolute mean difference is at least 0.001 nats "
              f"({sum(q['differs'] for q in pairs)} of {len(pairs)} pairs). All pairs are in `pairs.csv`.",
              ""]
        L += table(["screen", "better", "worse", "by, % of L0"],
                   [[q["screen"]] + ([q["first"], q["second"]] if q["mean"] < 0 else [q["second"], q["first"]])
                    + [num(abs(q["pct_of_L0"]))] for q in pairs if q["differs"]])
        with open(os.path.join(self.out, "ten_screens.md"), "w") as f:
            f.write("\n".join(L).rstrip("\n") + "\n")

    def r9(self):
        """Six cells with the units renumbered; KL and D_rep on every batch at the closest cell."""
        rows = []
        for src in self.st.find("runs/r9/perm/*/summary.json"):
            s = self.st.json(src)
            L0, ce = s["L0"], self.ceff(s["model"])
            for p, P in s["positions"].items():
                for block, recs in P["records"].items():
                    for r in recs.values():
                        d, j = r["dL_raw"] / L0, J_of(r, L0, ce)
                        rows.append([key(s["model"]), int(p), block, r["gamma"], r["dL_raw"], 100 * d, r["KL"],
                                     r["rep"], ce, j, feasible(r, ce), (j - d) / -d if d < 0 else "", src])
        self.write("R9/renumbering.csv",
                   ["model", "position", "block", "gamma", "dL", "dL_pct_of_L0", "KL", "D_rep", "C_eff", "J",
                    "feasible", "shortfall", "source"], rows)
        every = []
        for src in self.st.find("runs/r9/r1b_kl/*.json"):
            s = self.st.json(src)
            L0, ce = s["L0"], self.ceff(s["model"])
            for r in s["rows"].values():
                j = [J_of(dict(gamma=r["gamma"], dL_raw=r["dL"], KL=r["KL_" + b], rep=r["rep_" + b]), L0, ce)
                     for b in ("first_batch", "mean")]
                every.append([s["tag"], key(s["model"]), s["construction"], pool_name(s["args"]["pool"]), s["position"],
                              r["gamma"], r["dL"], 100 * r["dL"] / L0, r["KL_first_batch"], r["KL_mean"],
                              r["rep_first_batch"], r["rep_mean"], ce, *j, src])
        self.write("R9/every_batch.csv",
                   ["run", "model", "construction", "pool", "position", "gamma", "dL", "dL_pct_of_L0",
                    "KL_first_batch", "KL_every_batch", "D_rep_first_batch", "D_rep_every_batch", "C_eff",
                    "J_first_batch", "J_every_batch", "source"], every)
        return rows, every


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(here))
    ap.add_argument("--out", default=here)
    ap.add_argument("--check", action="store_true", help="also print the totals of each experiment")
    a = ap.parse_args()
    st = Store(a.root)

    C = ceff_table(st)
    missing = [m for m in MODELS if m not in C]
    if missing:
        sys.exit(f"no latency file for {', '.join(missing)}")
    write(os.path.join(a.out, "ceff.csv"), ["model", "param_share", "latency", "C_eff", "timed", "source"],
          [[m] + [repr(C[m][k]) for k in ("param_frac", "latency", "C_eff")] + [C[m]["timed"], C[m]["source"]]
           for m in MODELS])

    res = Results(st, C, a.out)
    res.first_screens()
    res.full_screens()
    res.r5()
    res.later_screens()
    res.constructions()
    confirmed = res.confirmation()
    renumbered, every = res.r9()
    res.write("summary.csv", SUMMARY, res.summary)
    S = [dict(zip(SUMMARY, r)) for r in res.summary]
    print(f"{len(S)} screens, {sum(r['points'] for r in S)} grid points with gamma > 0, "
          f"gates kept: {sum(r['gates_kept'] for r in S)}")
    assert res.flags == 0, f"{res.flags} feasibility flags differ from the stored ones"
    if a.check:
        print("C_eff:", {m: round(C[m]["C_eff"], 4) for m in MODELS})
        print("grid points above the price of the block:", res.above)
        for e in dict.fromkeys(r["experiment"] for r in S):
            v = [r for r in S if r["experiment"] == e]
            line = f"  {e}: {len(v)} screens, {sum(r['points'] for r in v)} grid points"
            b = min((r for r in v if r["min_J"] != ""), key=lambda r: r["min_J"])
            line += (f"; smallest J {'>= ' if b['min_J_is'] != 'exact' else ''}{b['min_J']:+.4f} "
                     f"({b['screen']}, position {b['at_position']}, gamma {b['at_gamma']:g})")
            v = [r for r in v if r["min_shortfall"] != ""]
            if v:
                b = min(v, key=lambda r: r["min_shortfall"])
                line += (f"; smallest shortfall {b['min_shortfall']:.1f}x ({b['screen']}, position "
                         f"{b['sf_position']}, gamma {b['sf_gamma']:g})")
            print(line)
        v = [r for r in confirmed if r["experiment"] == "R14"]
        f = [r for r in v if r["shortfall"] != ""]
        s = min(f, key=lambda r: r["shortfall"])
        print(f"  R14: {len(v)} cells on their confirmation pools; J from {min(r['J'] for r in v):+.4f} to "
              f"{max(r['J'] for r in v):+.4f}; loss lower in {len(f)}; smallest shortfall {s['shortfall']:.1f}x "
              f"({s['screen']}, {s['construction']}, position {s['position']}, gamma {s['gamma']:g})")
        rate = 0.076 / 36 / price(C["gpt2-large"]["C_eff"], 0)      # Kaplan et al.: one of 36 blocks, alpha_N = 0.076
        for k in (("R1b", "", "copy_next"), ("R14", "gpt2-large_D", "copy_next")):
            r = next(r for r in confirmed if (r["experiment"], r["screen"], r["construction"]) == k)
            print(f"    {k[0]}, copy_next at ({r['position']}, {r['gamma']:g}) on {r['pool']}: break-even multiplier "
                  f"{r['break_even_multiplier']:.3f} [{r['multiplier_ci_lo']:.2f}, {r['multiplier_ci_hi']:.2f}], below "
                  f"{rate:.3f} (scaling law) in {(res.m_draws[k] < rate).mean():.2f} of the resamples")
        b, f = min(renumbered, key=lambda r: r[9]), [r for r in renumbered if r[10] and r[11] != ""]
        s = min(f, key=lambda r: r[11])
        print(f"  R9, renumbering: {len(renumbered)} evaluations; smallest J {b[9]:+.4f} ({b[0]}, position {b[1]}, "
              f"{b[2]}, gamma {b[3]:g}); smallest shortfall {s[11]:.1f}x ({s[0]}, position {s[1]}, {s[2]}, "
              f"gamma {s[3]:g})")
        b = min(every, key=lambda r: r[14])
        print(f"  R9, every batch: {len(every)} evaluations; smallest J {b[14]:+.4f} ({b[0]}, gamma {b[5]:g})")


if __name__ == "__main__":
    main()
