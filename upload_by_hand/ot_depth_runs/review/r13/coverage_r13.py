#!/usr/bin/env python3
"""R13 (review/r13/PLAN.md): naive and copy_next on the four Pythia models of
Table 1, pool A, in the two stages of R11. No stored screen holds a cell of
these constructions on these models; the check below makes sure of it and
that the stored base losses on pool A agree. Writes r13_jobs.txt. CPU only,
numpy only, run from ot_depth_runs/, with DIR holding the unpacked
review/r2/r2_results.tgz, review/r345/r345_results.tgz and
review/r4b_r1b/r4b_r1b_results.tgz:

    python3 review/r13/coverage_r13.py --stored-root runs --stored-root DIR [--write-jobs]
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))        # ot_depth_runs
sys.path.insert(0, os.path.join(HERE, "..", "r10"))
sys.path.insert(0, os.path.join(HERE, "..", "r11"))
import coverage as cv      # noqa: E402  MODELS, SOURCES, load_source
import coverage_r11 as c11  # noqa: E402  STAGE1, STAGE2, TOPK, SEC_FULL

JOBS = os.path.join(ROOT, "r13_jobs.txt")
MODELS = ["pythia-410m", "pythia-1b", "pythia-1.4b", "pythia-2.8b"]
ARMS = ["naive", "copy_next"]
BUILD_S = 2      # seconds per block of naive or copy_next (no matching)


def gstr(gs):
    return ",".join(f"{g:g}" for g in gs)


def job_lines():
    lines = ["# R13 (review/r13/PLAN.md), written by review/r13/coverage_r13.py --write-jobs.",
             "# One job per line:",
             "#   TAG MODEL REVISION SEL_POOL SEL_TAG L0 ARM POSITIONS GAMMAS MINUTES STAGE2",
             "# L0: base loss of the stored screens of Table 1 on pool A (checked by the job).",
             "# STAGE2: K:EXTRA:GAMMAS: after stage 1 the same job runs GAMMAS at the K",
             "# positions of stage 1 with the lowest minimum, over the stage-1 gates, of",
             "# the mean loss change (R2's rule; none if every minimum is >= 0)."]
    total = 0.0
    for m in MODELS:
        mk, rev, pool, ptag, L0, npos = cv.MODELS[m]
        per_pos = c11.SEC_FULL[m] * (len(c11.STAGE1) + 1.2) / 11.2 + BUILD_S
        for arm in ARMS:
            sec = npos * per_pos + 300 + c11.TOPK * per_pos + 120
            total += sec
            mins = max(30, int(-(-2 * sec // 900)) * 15)
            lines.append(" ".join([f"{m}_A_{arm}", mk, rev, pool, ptag, L0, arm, "all",
                                   gstr(c11.STAGE1), str(mins),
                                   f"{c11.TOPK}:-:{gstr(c11.STAGE2)}"]))
    return lines, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-root", action="append", required=True)
    ap.add_argument("--write-jobs", action="store_true")
    a = ap.parse_args()
    problems = []
    # no stored screen of naive or copy_next on a Pythia model
    for r in a.stored_root:
        for p in glob.glob(os.path.join(r, "**", "summary.json"), recursive=True):
            try:
                s = json.load(open(p))
            except Exception:                                   # noqa: BLE001
                continue
            c = s.get("construction") or s.get("arm")
            if "pythia" in str(s.get("model", "")).lower() and c in ARMS:
                problems.append(f"stored {c} screen on {s['model']}: {p}")
    # the base losses of the stored screens on pool A agree with Table 1's
    for m in MODELS:
        L0 = float(cv.MODELS[m][4])
        for n in cv.SOURCES.get((m, "barycenter"), []):
            s = cv.load_source(a.stored_root, n)
            if s and s["pool_sha"].startswith("f252518f") and abs(s["L0"] - L0) > 1e-5:
                problems.append(f"{m}: {n} has L0 {s['L0']} (Table 1: {L0})")
    lines, total = job_lines()
    if a.write_jobs:
        if problems:
            sys.exit("not written:\n  " + "\n  ".join(problems))
        open(JOBS, "w").write("\n".join(lines) + "\n")
        print(f"wrote {JOBS}")
    if open(JOBS).read() != "\n".join(lines) + "\n":
        problems.append("r13_jobs.txt differs (run with --write-jobs)")
    for line in lines:
        if not line.startswith("#"):
            f = line.split()
            print(f"{f[0]:26s} positions all, gates {f[8]}, stage 2 {f[10]}, {f[9]} min")
    print(f"jobs {len(MODELS) * len(ARMS)}; estimated {total / 3600:.1f} GPU-hours")
    if problems:
        print("CHECK FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("CHECK OK: no stored cell of these constructions on these models; "
          "r13_jobs.txt matches")


if __name__ == "__main__":
    main()
