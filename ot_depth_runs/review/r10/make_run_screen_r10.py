#!/usr/bin/env python3
"""Writes run_screen_r10.py from run_screen_r8.py by the edits listed below.

The R10 runner is the R8 runner with (1) the arms of r10_constructions.py,
(2) no restriction to SwiGLU models, (3) a check of the base loss against the
stored screens, (4) an optional list of gamma values in place of the grid.
Screening, refinement, selection and locking are R8's lines,
unchanged. Every edit must match exactly once, so a change of run_screen_r8.py
stops this script.

    python3 review/r10/make_run_screen_r10.py           # write
    python3 review/r10/make_run_screen_r10.py --check   # compare with the file
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))        # ot_depth_runs
SRC = os.path.join(ROOT, "run_screen_r8.py")
DST = os.path.join(ROOT, "run_screen_r10.py")

EDITS = [
    # 1. docstring
    ('''"""R8 screen (review/r8/PLAN.md, Sections 5-6): several arms x all insertion
positions x FULL_GRID on one pool, then per-arm refinement and locking.
''',
     '''"""R10 screen (review/r10/PLAN.md): the R8 screen for every architecture,
with the arms of r10_constructions.py (hard_ot, barycenter, naive, copy_next).
Several arms x all insertion positions x FULL_GRID on one pool, in one process
(one base pass, the same batches for every arm), then per-arm refinement and
locking.

Written from run_screen_r8.py by review/r10/make_run_screen_r10.py; the
differences are the arms, the architectures and the check of the base loss.
'''),
    ('''and in <out>/: otdus_diagnostics.json (V5, OT-DUS arms), run_meta.json.
''',
     '''and in <out>/: run_meta.json.
'''),
    # 2. constructions
    ('''import r8_constructions as r8
''',
     '''import r8_constructions as r8
import r10_constructions as r10
'''),
    ('''                    help="comma list from " + ",".join(r8.ARMS))''',
     '''                    help="comma list from " + ",".join(r10.ARMS))'''),
    ('''    ap.add_argument("--otdus-device", default=None,
                    help="device for the OT-DUS Sinkhorn plans (default: --device)")
''', ''),
    ('''    ap.add_argument("--plan", default="review/r8/PLAN.md")
''',
     '''    ap.add_argument("--plan", default="review/r10/PLAN.md")
    ap.add_argument("--expect-L0", type=float, default=None,
                    help="base loss of the stored screen on this pool")
    ap.add_argument("--L0-tol", type=float, default=1e-5)
'''),
    ('''        if arm not in r8.ARMS:
            sys.exit(f"unknown arm {arm}; choose from {r8.ARMS}")
''',
     '''        if arm not in r10.ARMS:
            sys.exit(f"unknown arm {arm}; choose from {r10.ARMS}")
'''),
    # 3. every architecture
    ('''    if od.arch_of(model) != "llama":
        sys.exit("R8 runner is for llama-family models")
''', ''),
    # 4. base loss against the stored screen (same model, pool and batches)
    ('''          f"batches={tuple(pool.shape)}", flush=True)
''',
     '''          f"batches={tuple(pool.shape)}", flush=True)
    L0_check = None
    if a.expect_L0 is not None:
        L0_check = dict(expected=a.expect_L0, diff=L0 - a.expect_L0,
                        tol=a.L0_tol)
        print(f"L0 - stored L0 = {L0 - a.expect_L0:+.3e} "
              f"(tolerance {a.L0_tol:g})", flush=True)
        if abs(L0 - a.expect_L0) > a.L0_tol:
            sys.exit("L0 differs from the stored screen: not the same model, "
                     "pool or batches")
'''),
    ('''    builder = r8.R8Builder(model, a.tau, bary, a.otdus_device or a.device,
                           verbose=True)
''',
     '''    builder = r10.R10Builder(model, a.tau, bary, a.device, verbose=True)
'''),
    ('''    if any(a_.startswith("otdus") for a_ in arms):
        json.dump(builder.diag, open(os.path.join(a.out,
                  "otdus_diagnostics.json"), "w"), indent=1, default=_jsonable)

''', ''),
    # 5. provenance
    ('''                r8_constructions_sha256=file_sha(r8.__file__),
                runner_sha256=file_sha(__file__), arms=arms,
''',
     '''                r8_constructions_sha256=file_sha(r8.__file__),
                r10_constructions_sha256=file_sha(r10.__file__),
                runner_sha256=file_sha(__file__), arms=arms,
                L0_check=L0_check,
'''),
    # 6. a list of gamma values in place of --grid, so that cells already
    #    measured in stored screens are not run again
    ('''    ap.add_argument("--grid", default="full", choices=["full", "small"])
''',
     '''    ap.add_argument("--grid", default="full", choices=["full", "small"])
    ap.add_argument("--gammas", default=None,
                    help="comma list of gamma > 0, evaluated instead of --grid "
                         "(gamma = 0 is always included)")
'''),
    ('''    grid = od.FULL_GRID if a.grid == "full" else od.SMALL_GRID
''',
     '''    grid = od.FULL_GRID if a.grid == "full" else od.SMALL_GRID
    if a.gammas:
        grid = [0.0] + sorted({float(x) for x in a.gammas.split(",")
                               if x.strip() and float(x) > 0})
'''),
]


def build():
    s = open(SRC).read()
    for old, new in EDITS:
        if s.count(old) != 1:
            sys.exit(f"edit does not match exactly once ({s.count(old)}x):\n{old}")
        s = s.replace(old, new)
    return s


if __name__ == "__main__":
    out = build()
    if "--check" in sys.argv:
        same = os.path.exists(DST) and open(DST).read() == out
        print("run_screen_r10.py", "matches" if same else "DIFFERS from",
              "run_screen_r8.py + edits")
        sys.exit(0 if same else 1)
    open(DST, "w").write(out)
    print(f"wrote {DST} ({len(EDITS)} edits)")
