#!/usr/bin/env python3
"""R12 (review/r12/PLAN.md): naive and copy_next on the GPT-2 Large screens of
the R11 comparison where they are missing or cover only one or two positions.
Writes r12_jobs.txt and checks it against the stored screens: no job runs a
cell that a stored screen holds, and the stored base losses of a pool agree.
CPU only, numpy only, run from ot_depth_runs/, with DIR holding the unpacked
review/r2/r2_results.tgz, review/r345/r345_results.tgz and
review/r4b_r1b/r4b_r1b_results.tgz:

    python3 review/r12/coverage_r12.py --stored-root runs --stored-root DIR \
        --stored-root review/r1/runs [--write-jobs]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))        # ot_depth_runs
sys.path.insert(0, os.path.join(HERE, "..", "r10"))
sys.path.insert(0, os.path.join(HERE, "..", "r11"))
import coverage as cv      # noqa: E402  FULL, gkey, load_source
import coverage_r11 as c11  # noqa: E402  STAGE1, STAGE2, TOPK, MODEL, POOLS, SEC_FULL

JOBS = os.path.join(ROOT, "r12_jobs.txt")
M = "gpt2-large"
MK, REV, NPOS = c11.MODEL[M]
POOLS = dict(c11.POOLS)
# stored screens of GPT-2 Large on each pool, for the base loss (any construction)
L0_SOURCES = {"A": ["r2_e5_poolA", "r2_e3_hard_ot", "r5:naive", "r1_copy_next_p34_A"],
              "D": ["r2_e5_poolD", "r1_copy_next_p34_D"],
              "E": ["r2_e5_poolE", "r1_copy_next_p34_E"],
              "H": ["r4b_gpt2_bary_H", "r4b_gpt2_copy_H"]}
# (pool, arm, stored screens of that arm on that pool, extra positions of stage 2:
#  the positions where copy_next has the full grid, as in R11)
RUN = [
    ("A", "naive", ["r5:naive"], [0, 1, 34]),          # R5: naive at 11, full grid
    ("H", "naive", [], [11, 34]),
    ("D", "naive", [], [34]),
    ("E", "naive", [], [34]),
    ("H", "copy_next", ["r4b_gpt2_copy_H"], []),       # R4b: 11 and 34, full grid
    ("D", "copy_next", ["r1_copy_next_p34_D"], []),    # R1: 34, full grid
    ("E", "copy_next", ["r1_copy_next_p34_E"], []),
]
BUILD_S = 2      # seconds per block of naive or copy_next (no matching)


def gstr(gs):
    return ",".join(f"{g:g}" for g in gs)


def stored(roots):
    """Cells per (pool, arm), base losses per pool, problems."""
    cells, L0s, problems = {}, {}, []
    for p, names in L0_SOURCES.items():
        for n in names:
            s = cv.load_source(roots, n)
            if s is None:
                problems.append(f"{p}: stored screen {n} not found")
                continue
            if not s["pool_sha"].startswith(POOLS[p][1]):
                problems.append(f"{p}: {n} is on another pool")
            L0s.setdefault(p, []).append((n, s["L0"]))
        L = [v for _, v in L0s.get(p, [])]
        if L and max(L) - min(L) > 1e-5:
            problems.append(f"{p}: stored base losses differ by {max(L) - min(L):.1e}")
    for p, arm, names, _ in RUN:
        have = {}
        for n in names:
            s = cv.load_source(roots, n)
            if s is None:
                problems.append(f"{p} {arm}: stored screen {n} not found")
                continue
            have.update(s["cells"])
        cells[(p, arm)] = have
    return cells, L0s, problems


def job_lines(cells, L0s):
    lines = ["# R12 (review/r12/PLAN.md), written by review/r12/coverage_r12.py --write-jobs.",
             "# One job per line:",
             "#   TAG MODEL REVISION SEL_POOL SEL_TAG L0 ARM POSITIONS GAMMAS MINUTES STAGE2",
             "# POSITIONS: every position whose full grid no stored screen holds.",
             "# L0: base loss of the stored screens on SEL_POOL (checked by the job).",
             "# STAGE2: K:EXTRA:GAMMAS: after stage 1 the same job runs GAMMAS at the K",
             "# positions of stage 1 with the lowest minimum, over the stage-1 gates, of",
             "# the mean loss change (R2's rule; none if every minimum is >= 0) and at",
             "# EXTRA ('-': none)."]
    per_pos = c11.SEC_FULL[M] * (len(c11.STAGE1) + 1.2) / 11.2 + BUILD_S
    total = 0.0
    for p, arm, names, extra in RUN:
        full = {i for i in range(NPOS) if all((i, cv.gkey(g)) in cells[(p, arm)] for g in cv.FULL)}
        P = [i for i in range(NPOS) if i not in full]
        sec = len(P) * per_pos + 300 + (c11.TOPK + len(extra)) * per_pos + 120
        total += sec
        mins = max(30, int(-(-2 * sec // 900)) * 15)
        L0 = next(v for n, v in L0s[p] if n.startswith(("r2", "r4b")))
        lines.append(" ".join([f"{M}_{p}_{arm}", MK, REV, POOLS[p][0], p, repr(L0), arm,
                               "all" if not full else ",".join(map(str, P)), gstr(c11.STAGE1),
                               str(mins),
                               f"{c11.TOPK}:{','.join(map(str, extra)) or '-'}:{gstr(c11.STAGE2)}"]))
    return lines, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-root", action="append", required=True)
    ap.add_argument("--write-jobs", action="store_true")
    a = ap.parse_args()
    cells, L0s, problems = stored(a.stored_root)
    lines, total = job_lines(cells, L0s)
    if a.write_jobs:
        if problems:
            sys.exit("not written:\n  " + "\n  ".join(problems))
        open(JOBS, "w").write("\n".join(lines) + "\n")
        print(f"wrote {JOBS}")
    if open(JOBS).read() != "\n".join(lines) + "\n":
        problems.append("r12_jobs.txt differs from RUN (run with --write-jobs)")
    print(f"{'job':26s} {'stored':>6s} {'stage 1':>8s}  stage 2")
    for line in lines:
        f = line.split()
        if line.startswith("#"):
            continue
        tag, p, arm, pos, st2 = f[0], f[4], f[6], f[7], f[10]
        P = range(NPOS) if pos == "all" else [int(x) for x in pos.split(",")]
        job = {(i, cv.gkey(g)) for i in P for g in c11.STAGE1}
        have = set(cells[(p, arm)])
        if job & have:
            problems.append(f"{tag}: {len(job & have)} cells of stage 1 are stored")
        extra = [] if st2.split(":")[1] == "-" else [int(x) for x in st2.split(":")[1].split(",")]
        if {(i, cv.gkey(g)) for i in extra for g in c11.STAGE2} & have:
            problems.append(f"{tag}: stage-2 cells at {extra} are stored")
        print(f"{tag:26s} {len(have):6d} {len(job):8d}  {c11.TOPK} best + {extra or '-'}")
    print(f"jobs {len(RUN)}; estimated {total / 3600:.1f} GPU-hours")
    if problems:
        print("CHECK FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("CHECK OK: no job runs a stored cell; r12_jobs.txt matches RUN")


if __name__ == "__main__":
    main()
