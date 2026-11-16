#!/usr/bin/env python3
"""R2 position selection (CPU only, reads existing run outputs).

For every screen run under runs/ (e2_*, e3_*, e4_*, e5_*, e7_*, prereg410m_step*),
rank positions by the minimum, over the run's own gamma grid (gamma > 0), of the
mean paired loss change across selection batches (screen.npz "diffs",
shape [n_positions, n_gamma, n_batches]), and keep the 3 lowest. Writes
review/r2/positions.json with values, the run's original arguments (from the
npz "meta"), and the runs skipped with the reason.

usage (from ot_depth_runs/):  python3 review/r2/make_positions.py
"""
import json
import os

import numpy as np

RUNS = "runs"
OUT = os.path.join("review", "r2", "positions.json")
PREFIXES = ("e2_", "e3_", "e4_", "e5_", "e7_", "prereg410m_step")
SKIP = {
    "e4_step143000": "identical to e2_pythia-1.4b (step143000 is the final "
                     "checkpoint; screen.npz diffs equal elementwise, same L0 "
                     "and pool sha256)",
    "e4_step512": "every mean dL over (position, gamma > 0) is >= 0 "
                  "(minimum +1.43e-07); no candidate to probe",
    "e5_maxt": "not a screen run (max-t analysis of e5_pool*; no screen.npz)",
}
EXCLUDE_POS = {"e3_copy_next": {34: "covered by R1 (runs/r1_copy_next_p34_*)"}}
NOT_SELECTED = {
    "calibration_gpt2_v2": "calibration run, single fixed position; not part of R2",
    "calibration_gpt2_PREFIX_BUGGY_reference_only": "pre-fix reference run; not part of R2",
    "prereg410m_secondary_confirm": "secondary confirmation of the trajectory "
                                    "test, single position; not part of R2",
}
K = 3


def pool_rel(p):
    """Original runs record the pool either as pools/X or as an absolute
    ~/ot_depth_runs/pools/X path; R2 uses the relative form."""
    return "pools/" + os.path.basename(p)


def main():
    out = {"criterion": "min over gamma>0 of mean_batches(diffs[pos, gamma]); "
                        "3 lowest positions per run",
           "runs": {}, "skipped": {}, "not_selected": NOT_SELECTED}
    for r in sorted(os.listdir(RUNS)):
        if not r.startswith(PREFIXES):
            continue
        if r in SKIP:
            out["skipped"][r] = SKIP[r]
            continue
        z = np.load(os.path.join(RUNS, r, "screen.npz"))
        meta = json.loads(str(z["meta"]))
        gammas = [float(g) for g in z["gammas"]]
        positions = [int(p) for p in z["positions"]]
        m = z["diffs"].mean(-1)                      # [pos, gamma]
        nz = [gi for gi, g in enumerate(gammas) if g > 0]
        best = []
        for pi, pos in enumerate(positions):
            gi = min(nz, key=lambda k: m[pi, k])
            best.append((float(m[pi, gi]), pos, gammas[gi]))
        excl = EXCLUDE_POS.get(r, {})
        ranked = sorted(b for b in best if b[1] not in excl)
        top = ranked[:K]
        out["runs"][r] = {
            "model_key": meta["model_key"],
            "revision": meta.get("revision"),
            "construction": meta["construction"],
            "pool": pool_rel(meta["pool"]),
            "pool_original_arg": meta["pool"],
            "original_grid": meta["grid"],
            "n_batches": meta["n_batches"],
            "excluded_positions": {str(k): v for k, v in excl.items()},
            "top": [{"position": p, "min_mean_dL": v, "at_gamma": g}
                    for v, p, g in top],
            "positions_arg": ",".join(str(p) for _, p, _ in top),
            "refine_at": top[0][1],
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    for r, v in out["runs"].items():
        tops = "  ".join(f"{t['position']}:{t['min_mean_dL']:+.3e}@{t['at_gamma']:g}"
                         for t in v["top"])
        print(f"{r:24s} {v['model_key']:12s} rev={str(v['revision']):11s} "
              f"{v['construction']:10s} {v['pool']:24s} top3 {tops}")
    for r, why in out["skipped"].items():
        print(f"SKIP {r}: {why}")
    print("->", OUT)


if __name__ == "__main__":
    main()
