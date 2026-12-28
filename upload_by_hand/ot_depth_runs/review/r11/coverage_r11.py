#!/usr/bin/env python3
"""R11 (review/r11/PLAN.md): hard_ot on the four stored screens of the
barycenter outside Table 1 where other constructions were also screened, and
the gates of the barycenter that E5 and R2 lack at position 34 of GPT-2 Large
on D and E. Writes r11_jobs.txt and checks it against the stored screens: no
job runs a cell that a stored screen holds, and the stored base losses of a
screen agree. CPU only, numpy only, run from ot_depth_runs/, with DIR holding
the unpacked review/r2/r2_results.tgz, review/r345/r345_results.tgz and
review/r4b_r1b/r4b_r1b_results.tgz:

    python3 review/r11/coverage_r11.py --stored-root runs --stored-root DIR   # check r11_jobs.txt
    python3 review/r11/coverage_r11.py --stored-root runs --stored-root DIR --write-jobs

screens() lists all 36 stored screens of the barycenter outside Table 1; RUN
lists the six jobs of R11.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))        # ot_depth_runs
sys.path.insert(0, os.path.join(HERE, "..", "r10"))
import coverage as cv   # noqa: E402  FULL, gkey, find_dir, load_source

JOBS = os.path.join(ROOT, "r11_jobs.txt")
ARMS = ("hard_ot", "barycenter")
STEPS = [512, 1000, 2000, 4000, 8000, 16000, 32000, 64000]   # not the final 143000

STAGE1 = (0.01, 0.03, 0.1)      # stage 1: every position
STAGE2 = (0.2, 0.5, 1.0)        # stage 2: the TOPK best positions of stage 1 and the extra ones
TOPK = 3                        # R2's rule, applied by r11.sbatch to the stage-1 records
# (screen, arm, positions, gates, extra positions of stage 2; None: no stage 2)
RUN = [
    ("gpt2-large_D", "hard_ot", "all", STAGE1, [34]),       # copy_next at 34 (R1)
    ("gpt2-large_E", "hard_ot", "all", STAGE1, [34]),       # copy_next at 34 (R1)
    ("gpt2-large_H", "hard_ot", "all", STAGE1, [11, 34]),   # copy_next at 11 and 34 (R4b)
    ("llama-3.2-1b_H", "hard_ot", "all", "full", None),     # naive, copy_next, OT-DUS: full grid (R8)
    ("gpt2-large_D", "barycenter", [34], STAGE2, None),     # gates that E5 + R2 lack at 34
    ("gpt2-large_E", "barycenter", [34], STAGE2, None),
]

POOLS = {"A": ("pools/pool_A.jsonl", ("f252518f",)),
         "D": ("pools/D_sel.jsonl", ("55bb6091",)),
         "E": ("pools/E_sel.jsonl", ("0d44ee08",)),
         "H": ("pools_heldout/H_sel.jsonl", ("49cfa735",)),
         "OWT": ("pools/F_openwebtext.jsonl", ("510f59e8",)),
         "Wiki": ("pools/G_wikitext.jsonl", ("ad7de3da",))}
MODEL = {   # tag: (key for otdepth, revision of the final checkpoint, positions)
    "gpt2-large": ("gpt2-large", "32b71b12589c2f8d625668d2335a01cac3249519", 35),
    "pythia-410m": ("pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f", 23),
    "pythia-1b": ("pythia-1b", "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2", 15),
    "pythia-1.4b": ("pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79", 23),
    "pythia-2.8b": ("pythia-2.8b", "2a259cdd96a4beb1cdf467512e3904197345f6a9", 31),
    "llama-3.2-1b": ("meta-llama/Llama-3.2-1B",
                     "4e20de362430cd3b72f300e6b0f18e50e7166e08", 15),
}


def screens():
    """(tag, model tag, revision, pool, stored barycenter screens, stored hard_ot)."""
    S = []
    for p, runs in (("D", ["e5_poolD", "r2_e5_poolD"]),
                    ("E", ["e5_poolE", "r2_e5_poolE"]),
                    ("OWT", ["e7_openwebtext", "r2_e7_openwebtext"]),
                    ("Wiki", ["e7_wikitext", "r2_e7_wikitext"]),
                    ("H", ["r4b_gpt2_bary_H"])):
        S.append((f"gpt2-large_{p}", "gpt2-large", None, p, runs, []))
    for m, p, runs in (("pythia-410m", "H", ["r4_e2_pythia-410m"]),
                       ("pythia-410m", "D", ["r4b_e2_pythia-410m_D"]),
                       ("pythia-1b", "H", ["r4_e2_pythia-1b"]),
                       ("pythia-1.4b", "H", ["r4_e2_pythia-1.4b"]),
                       ("pythia-1.4b", "D", ["r4b_e2_pythia-1.4b_D"]),
                       ("pythia-2.8b", "H", ["r4_e2_pythia-2.8b"])):
        S.append((f"{m}_{p}", m, None, p, runs, []))
    for s in STEPS:
        S.append((f"pythia-410m-step{s}_A", "pythia-410m", f"step{s}", "A",
                  [f"r3_prereg410m_step{s}", f"prereg410m_step{s}",
                   f"r2_prereg410m_step{s}"], []))
        S.append((f"pythia-410m-step{s}_H", "pythia-410m", f"step{s}", "H",
                  [f"r4_prereg410m_step{s}"], []))
        S.append((f"pythia-1.4b-step{s}_A", "pythia-1.4b", f"step{s}", "A",
                  [f"e4_step{s}", f"r2_e4_step{s}"], []))
    S.append(("llama-3.2-1b_H", "llama-3.2-1b", None, "H", ["r8/pile_H/barycenter"], []))
    return S


# seconds per position for the 10 gates of the full grid with the timing of
# C_eff, and per block build, from the R10 jobs on the same H100s
SEC_FULL = {"gpt2-large": 141, "pythia-410m": 60, "pythia-1b": 117,
            "pythia-1.4b": 164, "pythia-2.8b": 322, "llama-3.2-1b": 157}
BUILD = {"hard_ot": {"gpt2-large": 17, "pythia-410m": 12, "pythia-1b": 105,
                     "pythia-1.4b": 86, "pythia-2.8b": 154, "llama-3.2-1b": 129},
         "barycenter": {"gpt2-large": 5, "pythia-410m": 3, "pythia-1b": 5,
                        "pythia-1.4b": 12, "pythia-2.8b": 19, "llama-3.2-1b": 12}}


def job_seconds(m, arm, npos, ngam):
    return npos * (SEC_FULL[m] * (ngam + 1.2) / 11.2 + BUILD[arm][m]) + 300


def stored(roots):
    out, L0s, problems = {}, {}, []
    for tag, m, rev, p, bary, hard in screens():
        for arm, names in (("barycenter", bary), ("hard_ot", hard)):
            have = {}
            for n in names:
                s = cv.load_source(roots, n)
                if s is None:
                    if not n.startswith("r2_") and not n.startswith("prereg"):
                        problems.append(f"{tag} {arm}: stored screen {n} not found")
                    continue
                if not s["pool_sha"].startswith(POOLS[p][1]):
                    problems.append(f"{tag} {arm}: {n} is on another pool")
                if s["n_batches"] != 25:
                    problems.append(f"{tag} {arm}: {n} has {s['n_batches']} batches")
                L0s.setdefault(tag, []).append((n, s["L0"]))
                for c, v in s["cells"].items():
                    if c in have and abs(have[c][0] - v) > 1e-5:
                        problems.append(f"{tag} {arm}: {n} and {have[c][1]} differ "
                                        f"at {c} by {abs(have[c][0] - v):.1e}")
                    have.setdefault(c, (v, n))
            out[(tag, arm)] = have
        L = [v for _, v in L0s.get(tag, [])]
        if L and max(L) - min(L) > 1e-5:
            problems.append(f"{tag}: stored base losses differ by {max(L) - min(L):.1e}")
    return out, L0s, problems


def gates_str(gs):
    return "full" if gs == "full" else ",".join(f"{g:g}" for g in gs)


def job_lines(L0s):
    """The lines of r11_jobs.txt and the estimated GPU seconds."""
    lines = ["# R11 (review/r11/PLAN.md), written by review/r11/coverage_r11.py --write-jobs.",
             "# One job per line:",
             "#   TAG MODEL REVISION SEL_POOL SEL_TAG L0 ARM POSITIONS GAMMAS MINUTES STAGE2",
             "# POSITIONS: 'all' or a list; GAMMAS: 'full' (the full grid) or a list.",
             "# L0: base loss of the stored screen on SEL_POOL (checked by the job).",
             "# STAGE2: '-', or K:EXTRA:GAMMAS: after stage 1 the same job runs GAMMAS at",
             "# the K positions with the lowest minimum, over the stage-1 gates, of the",
             "# mean loss change (R2's rule; none if every minimum is >= 0) and at EXTRA."]
    scr = {t: (m, rev, p) for t, m, rev, p, *_ in screens()}
    total = 0.0
    for screen, arm, pos, gs, extra in RUN:
        m, rev, p = scr[screen]
        mk, rev_final, npos = MODEL[m]
        L0 = min(L0s[screen], key=lambda t: (not t[0].startswith(("r2", "r3", "r4", "r8")),))[1]
        P = npos if pos == "all" else len(pos)
        ng = 10 if gs == "full" else len(gs)
        sec = job_seconds(m, arm, P, ng)
        st2 = "-"
        if extra is not None:
            sec += (TOPK + len(extra)) * (SEC_FULL[m] * (len(STAGE2) + 1.2) / 11.2
                                          + BUILD[arm][m]) + 120
            st2 = f"{TOPK}:{','.join(map(str, extra))}:{gates_str(STAGE2)}"
        total += sec
        mins = max(30, int(-(-2 * sec // 900)) * 15)
        lines.append(" ".join([f"{screen}_{arm}", mk, rev or rev_final, POOLS[p][0], p,
                               repr(L0), arm, "all" if pos == "all" else ",".join(map(str, pos)),
                               gates_str(gs), str(mins), st2]))
    return lines, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored-root", action="append", required=True)
    ap.add_argument("--write-jobs", action="store_true")
    a = ap.parse_args()
    have, L0s, problems = stored(a.stored_root)
    lines, total = job_lines(L0s)
    if a.write_jobs:
        if problems:
            sys.exit("not written:\n  " + "\n  ".join(problems))
        open(JOBS, "w").write("\n".join(lines) + "\n")
        print(f"wrote {JOBS}")
    if open(JOBS).read() != "\n".join(lines) + "\n":
        problems.append("r11_jobs.txt differs from RUN (run with --write-jobs)")
    scr = {t: m for t, m, *_ in screens()}
    print(f"{'job':26s} {'stored':>6s} {'stage 1':>8s}  stage 2")
    for screen, arm, pos, gs, extra in RUN:
        m = scr[screen]
        P = range(MODEL[m][2]) if pos == "all" else pos
        G = cv.FULL if gs == "full" else gs
        cells = {(i, cv.gkey(g)) for i in P for g in G}
        h = set(have.get((screen, arm), {}))
        if cells & h:
            problems.append(f"{screen} {arm}: {len(cells & h)} cells of stage 1 are stored")
        if extra is not None:
            e2 = {(i, cv.gkey(g)) for i in extra for g in STAGE2}
            if e2 & h:
                problems.append(f"{screen} {arm}: stage-2 cells at {extra} are stored")
            if any(i >= MODEL[m][2] for i in extra):
                problems.append(f"{screen}: extra position outside the model")
        print(f"{screen + '_' + arm:26s} {len(h):6d} {len(cells):8d}  "
              + ("-" if extra is None else f"{TOPK} best + {extra} x {gates_str(STAGE2)}"))
    print(f"jobs {len(RUN)}; estimated {total / 3600:.1f} GPU-hours")
    if problems:
        print("CHECK FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("CHECK OK: no job runs a stored cell; r11_jobs.txt matches RUN")


if __name__ == "__main__":
    main()
