#!/usr/bin/env python3
"""R14: the comparison of constructions on the ten screens that have more than
two of them (review/r14/PLAN.md), stored screens and R10-R13 joined, and the
cells of the out-of-sample check. CPU only, numpy only.

    cd ot_depth_runs
    python3 review/r14/table_r14.py --stored-root runs --stored-root DIR \
        --stored-root review/r1/runs --out review/r14/results [--write-cells]

DIR holds the unpacked review/r2/r2_results.tgz, review/r345/r345_results.tgz
and review/r4b_r1b/r4b_r1b_results.tgz. The best cell of a construction is
that of review/r11/table_r11.py (T1): the largest loss reduction within the
KL and drift tolerances over the grid points it has; ties go to the smaller
gamma, then the smaller position. With --write-cells (only when every source
is present) the cells and the jobs of R14 are written to r14_cells.json and
r14_jobs.txt.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))        # ot_depth_runs
sys.path.insert(0, os.path.join(HERE, "..", "r10"))
sys.path.insert(0, os.path.join(HERE, "..", "r11"))
sys.path.insert(0, os.path.join(HERE, "..", "latency_extra"))
import coverage as cv          # noqa: E402  MODELS, SOURCES, find_dir
import table_r10 as t10        # noqa: E402  cells_of_screen, cells_of_r5, J_parts
import table_r11 as t11        # noqa: E402  summary, ok_tol
import ceff_corrected as cc    # noqa: E402
import coverage_r11 as c11     # noqa: E402  SEC_FULL, BUILD (timing of the R10 jobs)

KEY = {m: v[0] for m, v in cv.MODELS.items()}
REV = {m: v[1] for m, v in cv.MODELS.items()}
SEL = {"A": ("pools/pool_A.jsonl", "f252518f92f819ba983580f8e0de38de02da21167b22c4f296b55356627ad78a"),
       "D": ("pools/D_sel.jsonl", "55bb609161909391a875c41aaabd6f4ea5acf2344ca4b8a366f4bc98491015b5"),
       "E": ("pools/E_sel.jsonl", "0d44ee08c16a9868850990f408bddaf5db70f8f7bf380ddf780956c2a1b9173e"),
       "H": ("pools_heldout/H_sel.jsonl", "49cfa7352d9dd33638cfc72ca2a1a217071ce6d573cf802c519e25e99e7a33dc"),
       "FWE": ("pools_r8/L_sel.jsonl", "9484d0e485e7360f961761af758db407fd9aa16a2d672a6df55c9a411cbf37da")}
CONF = {"A": ("C", "pools/C_final.jsonl"), "D": ("C", "pools/C_final.jsonl"),
        "E": ("C", "pools/C_final.jsonl"), "H": ("Hconf", "pools_heldout/H_conf.jsonl"),
        "FWE": ("Lconf", "pools_r8/L_conf.jsonl")}
CONF_SHA = {"pools/C_final.jsonl": "22937885eae14a9d5e8a1699dda3832a4a9867ca153cfdcf72bb3fcfe66a4ed2",
            "pools_heldout/H_conf.jsonl": "af7b0da37ea9d5e5be180ae84ee0d464c158591dd7d1092270665715957f1248",
            "pools_r8/L_conf.jsonl": "d1804e49f57c3cae692c22f1dd5aa6aeb95def4a8e5a5ede528bfb0bc1b4e525"}
# stored base losses on a confirmation pool (40 batches): R1b/R9 and R8
L0_CONF = {("gpt2-large", "C"): 2.749914714694023, ("llama-3.2-1b", "Lconf"): 2.383135363459587}
ARMS4 = ["hard_ot", "barycenter", "naive", "copy_next"]


def gelu_screen(m, p, srcs):
    return (m, cv.MODELS[m][5], p, srcs)


def stage(prefix, tag, arm):
    return [f"{prefix}:{tag}/{arm}", f"{prefix}:{tag}/stage2/{arm}"]


SCREENS = {
    "gpt2-large_A": gelu_screen("gpt2-large", "A", {
        "hard_ot": ["e3_hard_ot", "r2_e3_hard_ot", "r5:hard_ot", "r10:gpt2-large_hard_ot/hard_ot"],
        "barycenter": ["e5_poolA", "r2_e5_poolA", "r5:barycenter",
                       "r10:gpt2-large_barycenter/barycenter"],
        "naive": ["r5:naive"] + stage("r12", "gpt2-large_A_naive", "naive"),
        "copy_next": ["e3_copy_next", "r2_e3_copy_next", "r1_copy_next_p34_A", "r5:copy_next"]}),
}
for p in ("D", "E"):
    SCREENS[f"gpt2-large_{p}"] = gelu_screen("gpt2-large", p, {
        "hard_ot": stage("r11", f"gpt2-large_{p}_hard_ot", "hard_ot"),
        "barycenter": [f"e5_pool{p}", f"r2_e5_pool{p}", f"r11:gpt2-large_{p}_barycenter/barycenter"],
        "naive": stage("r12", f"gpt2-large_{p}_naive", "naive"),
        "copy_next": [f"r1_copy_next_p34_{p}"] + stage("r12", f"gpt2-large_{p}_copy_next", "copy_next")})
SCREENS["gpt2-large_H"] = gelu_screen("gpt2-large", "H", {
    "hard_ot": stage("r11", "gpt2-large_H_hard_ot", "hard_ot"),
    "barycenter": ["r4b_gpt2_bary_H"],
    "naive": stage("r12", "gpt2-large_H_naive", "naive"),
    "copy_next": ["r4b_gpt2_copy_H"] + stage("r12", "gpt2-large_H_copy_next", "copy_next")})
for m in ("pythia-410m", "pythia-1b", "pythia-1.4b", "pythia-2.8b"):
    bary = list(cv.SOURCES[(m, "barycenter")])
    if m != "pythia-410m":
        bary.append(f"r10:{m}_barycenter/barycenter")
    SCREENS[f"{m}_A"] = gelu_screen(m, "A", {
        "hard_ot": [f"r10:{m}_hard_ot/hard_ot"], "barycenter": bary,
        "naive": stage("r13", f"{m}_A_naive", "naive"),
        "copy_next": stage("r13", f"{m}_A_copy_next", "copy_next")})
SCREENS["llama-3.2-1b_FWE"] = ("llama-3.2-1b", 15, "FWE", {
    "hard_ot": ["r10:llama-3.2-1b_hard_ot/hard_ot"],
    "barycenter": ["r8/fwe_sel_ours/barycenter"], "naive": ["r8/fwe_sel_ours/naive"],
    "copy_next": ["r8/fwe_sel_ours/copy_next"],
    "otdus_released": ["r8/fwe_sel_otdus/otdus_released"],
    "otdus_aligned": ["r8/fwe_sel_otdus/otdus_aligned"]})
SCREENS["llama-3.2-1b_H"] = ("llama-3.2-1b", 15, "H", {
    "hard_ot": ["r11:llama-3.2-1b_H_hard_ot/hard_ot"],
    "barycenter": ["r8/pile_H/barycenter"], "naive": ["r8/pile_H/naive"],
    "copy_next": ["r8/pile_H/copy_next"], "otdus_released": ["r8/pile_H/otdus_released"],
    "otdus_aligned": ["r8/pile_H/otdus_aligned"]})


def load(sources, roots, prefix_roots, notes, missing, label):
    """{(i, g): cell (with 'dir', the directory of its source)}, base losses."""
    cells, bases, overlaps = {}, [], []
    for n in sources:
        if n.startswith("r5:"):
            d = cv.find_dir(roots, "r5_locked_gpt2")
            if d is None:
                missing.append(f"{label}: {n}")
                continue
            got, base, _ = t10.cells_of_r5(d, n[3:])
        else:
            pre = n.split(":")[0] if ":" in n else None
            d = (os.path.join(prefix_roots[pre], n.split(":", 1)[1]) if pre
                 else cv.find_dir(roots, n))
            if d is None or not os.path.exists(os.path.join(d, "summary.json")):
                missing.append(f"{label}: {n}")
                continue
            got, base, _ = t10.cells_of_screen(d, n)
        for v in got.values():
            v["dir"] = d
        if base is not None:
            bases.append((n, base))
        for c, v in got.items():
            if c in cells:
                overlaps.append(abs(cells[c]["diffs"].mean() - v["diffs"].mean()))
                if v["prio"] < cells[c]["prio"]:
                    cells[c] = v
            else:
                cells[c] = v
    if overlaps:
        notes.append(f"{label}: {len(overlaps)} cells in two sources, mean loss changes "
                     f"differ by at most {max(overlaps):.1e}")
    return cells, bases


def cand_sha(cell, i):
    try:
        S = json.load(open(os.path.join(cell["dir"], "summary.json")))
        return (S.get("cand_sha256") or {}).get(str(i))
    except Exception:                                       # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-root", action="append", required=True)
    for k in ("r10", "r11", "r12", "r13"):
        ap.add_argument(f"--{k}-root", default=f"runs/{k}")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--write-cells", action="store_true")
    ap.add_argument("--allow-missing", action="store_true",
                    help="tests only: write the cells of the sources that are present")
    ap.add_argument("--cells-out", default=ROOT,
                    help="directory for r14_cells.json and r14_jobs.txt")
    a = ap.parse_args()
    prefix_roots = {k: getattr(a, f"{k}_root") for k in ("r10", "r11", "r12", "r13")}
    os.makedirs(a.out, exist_ok=True)
    notes, problems, missing, res = [], [], [], {}
    jobs = {}
    for scr, (m, npos, p, srcs) in SCREENS.items():
        ceff = cc.ceff(KEY[m])
        cells, allb = {}, []
        for arm, s in srcs.items():
            cells[arm], b = load(s, a.stored_root, prefix_roots, notes, missing, f"{scr} {arm}")
            allb += b
        ref = allb[0][1]
        dev = max(float(np.abs(b - ref).max()) for _, b in allb)
        if dev > 1e-6:
            problems.append(f"{scr}: per-batch base losses differ between sources by {dev:.1e}")
        L0 = float(ref.mean())
        E = dict(model=m, pool=p, L0=L0, ceff=ceff, base_loss_max_diff=dev, arms={})
        for arm in srcs:
            if not cells[arm]:
                continue
            s = t11.summary(cells[arm], L0, ceff)
            s["positions_covered"] = len({i for i, g in cells[arm]})
            E["arms"][arm] = s
        res[scr] = E
        # ---- cells of R14 ------------------------------------------------------
        ctag, cpool = CONF[p]
        jtag = f"{m}_{ctag}"
        J = jobs.setdefault(jtag, dict(model_key=KEY[m], revision=REV[m], pool=cpool,
                                       pool_tag=ctag, L0_conf_expected=L0_CONF.get((m, ctag)),
                                       cells=[]))
        for arm in srcs:
            b = E["arms"].get(arm, {}).get("best")
            if not b:
                continue
            c = cells[arm][(b["i"], b["gamma"])]
            J["cells"].append(dict(screen=scr, arm=arm, i=b["i"], gamma=b["gamma"],
                                   dL_sel=b["dL"], rel_sel=b["rel"], selection_pool=SEL[p][0],
                                   selection_pool_sha256=SEL[p][1], source=c["src"],
                                   cand_sha256=cand_sha(c, b["i"])))

    # ---- report --------------------------------------------------------------
    L = ["R14: the constructions on the ten screens, stored screens and R10-R13 joined.",
         "Best cell = largest loss reduction within the KL and drift tolerances (grid",
         "points); shortfall = smallest break-even factor; ≥: lower bound (E-run cells).", ""]
    hdr = f"{'screen':18s} {'construction':15s} {'pos':>3s} {'cells':>5s} {'best cell (pos, gamma)':>25s} {'shortfall':>20s}"
    L.append(hdr)
    for scr, E in res.items():
        for arm, s in E["arms"].items():
            bc, sh, _ = t11.fmt_best(s)
            L.append(f"{scr:18s} {arm:15s} {s['positions_covered']:3d} {s['n_cells']:5d} "
                     f"{bc:>25s} {sh:>20s}")
        bests = {arm: s["best"]["rel"] for arm, s in E["arms"].items() if s["best"]}
        if bests:
            L.append(f"{'':18s} largest reduction: {min(bests, key=bests.get)}")
        L.append("")
    L.append("Cells of R14 (confirmation pool per job)")
    for jt, J in jobs.items():
        L.append(f"  {jt:22s} {J['pool']:28s} {len(J['cells'])} cells, block hash recorded for "
                 f"{sum(c['cand_sha256'] is not None for c in J['cells'])}")
    L.append("")
    L.append("Checks")
    for scr, E in res.items():
        L.append(f"  {scr:18s} L0 {E['L0']:.7f}; per-batch base losses of all sources equal to "
                 f"{E['base_loss_max_diff']:.1e}")
    for n in notes:
        L.append("  " + n)
    if missing:
        L.append(f"MISSING SOURCES ({len(missing)}):")
        L += ["  " + x for x in missing]
    if problems:
        L.append("PROBLEMS:")
        L += ["  " + x for x in problems]
    txt = "\n".join(L) + "\n"
    open(os.path.join(a.out, "r14_comparison.txt"), "w").write(txt)
    json.dump(res, open(os.path.join(a.out, "r14_comparison.json"), "w"), indent=1, default=float)
    print(txt, end="")
    if a.write_cells:
        if problems or (missing and not a.allow_missing):
            sys.exit("cells not written: sources missing or problems above")
        for J in jobs.values():
            for c in J["cells"]:
                if c["selection_pool_sha256"] == CONF_SHA[J["pool"]]:
                    sys.exit(f"{c['screen']} {c['arm']}: confirmation pool = selection pool")
        json.dump(dict(plan="review/r14/PLAN.md", rule="T1 of review/r11/table_r11.py",
                       jobs=jobs), open(os.path.join(a.cells_out, "r14_cells.json"), "w"), indent=1,
                  default=float)
        lines = ["# R14 (review/r14/PLAN.md), written by review/r14/table_r14.py --write-cells.",
                 "# One job per line: TAG MODEL REVISION POOL POOL_TAG MINUTES",
                 "# The cells of each job are in r14_cells.json."]
        for jt, J in jobs.items():
            m = jt.rsplit("_", 1)[0]
            ev = c11.SEC_FULL[m] / 11.2 * 40 / 25          # one gate on 40 batches
            sec = 300 + ev + sum(ev + c11.BUILD.get(c["arm"], {}).get(m, 120)
                                 for c in J["cells"])
            lines.append(" ".join([jt, J["model_key"], J["revision"], J["pool"], J["pool_tag"],
                                   str(max(30, int(-(-2 * sec // 900)) * 15))]))
        open(os.path.join(a.cells_out, "r14_jobs.txt"), "w").write("\n".join(lines) + "\n")
        print(f"wrote r14_cells.json and r14_jobs.txt: {len(jobs)} jobs, "
              f"{sum(len(J['cells']) for J in jobs.values())} cells")


if __name__ == "__main__":
    main()
