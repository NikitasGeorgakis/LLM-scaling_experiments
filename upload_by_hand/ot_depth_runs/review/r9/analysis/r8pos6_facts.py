#!/usr/bin/env python3
"""R9, item 2: the OT-DUS arms of R8 with converged plans, and half of the next block (runs/r9/r8pos6/).

usage, from ot_depth_runs/: python3 -I review/r9/analysis/r8pos6_facts.py .

Reads runs/r9/r8pos6/ and the screens of R8 (runs/r8/fwe_sel_otdus/, runs/r8/pile_H/) and prints:
  1. integrity: the inputs are the stored files of R8, the block rebuilt at position 6 is the one of R8, and
     every mean loss change is that of the stored per-batch differences;
  2. where the largest reduction of each arm lies in R8's screens, and which plans had stopped there;
  3. the plans of the log-domain solver at positions 0, 5, 6 and 14, and what they change in the weights;
  4. both arms at position 6 with these plans, against R8, at every gate;
  5. the block made of one half of the next block's projections, against otdus_released, at every position.
J uses the constants of GateConfig (as r1b_kl_facts.py) and the C_eff of results/ceff.csv.
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = sys.argv[1]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results"))
from ceff import of  # noqa: E402

ARMS = ("otdus_released", "otdus_aligned")
B_KL, B_REP = 0.05, 0.05
DELTA = 1e-3
CEFF = of("meta-llama/Llama-3.2-1B")


def path(*p):
    return os.path.join(ROOT, "runs", *p)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def r8(pool, arm):
    z = np.load(path("r8", pool, arm, "screen.npz"))
    return json.load(open(path("r8", pool, arm, "summary.json"))), z["diffs"], z["gammas"]


def cells(records):
    return [r for r in records.values() if r["gamma"] > 0]


def J(r, L0):
    return r["dL_raw"] / L0 + 2 * r["KL"] + r["rep"] + 0.5 * CEFF + 0.01 * r["gamma"] ** 2


def gate(records, L0):
    """the gate that the rule selects, and the smallest J over the feasible gates > 0"""
    ok = [(J(r, L0), r["gamma"], r["dL_raw"]) for r in cells(records)
          if r["dL_raw"] <= 0 and r["KL"] <= B_KL and r["rep"] <= B_REP]
    best = min(ok, default=(np.inf, 0.0, 0.0))
    return (best[1] if best[0] < 0 and best[2] < -DELTA else 0.0), min(J(r, L0) for r in cells(records))


def largest(records_by_pos):
    """largest reduction within the KL and drift tolerances: (position, gate, dL)"""
    dl, g, i = min((r["dL_raw"], r["gamma"], int(i)) for i, rec in records_by_pos.items() for r in cells(rec)
                   if r["KL"] <= B_KL and r["rep"] <= B_REP)
    return i, g, dl


S = json.load(open(path("r9", "r8pos6", "summary.json")))
D = np.load(path("r9", "r8pos6", "diffs.npz"))
L0, grid = S["L0"], D["grid"]
SEL = {a: r8("fwe_sel_otdus", a) for a in ARMS}
P = json.load(open(path("r8", "fwe_sel_otdus", "otdus_diagnostics.json")))

print("== 1. integrity")
ok = {
    "summary.json of R8's otdus_released is the file read by the job":
        S["r8_summary_sha256"] == sha(path("r8", "fwe_sel_otdus", ARMS[0], "summary.json")),
    "screen.npz of R8's otdus_released is the file read by the job":
        S["r8_screen_sha256"] == sha(path("r8", "fwe_sel_otdus", ARMS[0], "screen.npz")),
    "base loss, pool and grid are R8's":
        L0 == S["L0_r8"] == SEL[ARMS[0]][0]["L0_sel"] and S["pool_sha256"] == SEL[ARMS[0]][0]["pool_sha256"]
        and all(np.array_equal(grid, SEL[a][2]) for a in ARMS),
    "otdus_released rebuilt at position 6: state hash and per-batch losses of R8":
        S["reproduction"]["state_sha256"] == SEL[ARMS[0]][0]["cand_sha256"]["6"]
        and np.array_equal(D["otdus_released_rebuilt_p6"], SEL[ARMS[0]][1][6]),
}
for name, q, d in [(f"half_next, position {i}", S["half_next"][str(i)], D[f"half_next_p{i}"]) for i in range(15)] + \
        [(a, S["stable"]["6"][f"eval_{a[6:]}"], D[f"{a}_stable_p6"]) for a in ARMS]:
    ok[f"{name}: means of the stored per-batch differences"] = all(
        q["records"][f"{g}"]["dL_raw"] == d[k].mean() for k, g in enumerate(grid) if g > 0)
for k, v in ok.items():
    print(f"  {'ok ' if v else 'NO '} {k}")
assert all(ok.values())
print(f"  C_eff = {CEFF:.4f}, L0 = {L0:.6f}")

print("\n== 2. the largest reduction of each arm in R8's screens, and the plans that stopped with an error there")
for pool, name in (("fwe_sel_otdus", "FineWeb-Edu"), ("pile_H", "Pile validation (H)")):
    for a in ARMS:
        s = r8(pool, a)[0]
        i, g, dl = largest(s["records"])
        stopped = sorted({k.split(".weight")[0] for k, p in P[str(i)]["plans"].items() if p["numerical_error_break"]})
        print(f"  {name:20s} {a:15s} position {i}, gamma {g:g}: {dl:+.3e} nats ({100 * dl / s['L0_sel']:+.5f} %); "
              f"stopped: {', '.join(stopped) or 'none'}")
stops = {i: sorted({k.split('.weight')[0] for k, p in q["plans"].items() if p["numerical_error_break"]}) for i, q in P.items()}
print("  positions with such a plan:", {int(i): v for i, v in stops.items() if v})

print("\n== 3. the same plans from POT's log-domain solver in float64")
for i, q in S["stable"].items():
    pl, was = q["plans"], q["plans_as_run"]
    assert set(pl) == set(was)
    bad = [k for k, p in pl.items() if p["numerical_error_break"] or p["not_converged"]]
    dev = max(max(p["row_marginal_maxdev"], p["col_marginal_maxdev"]) for p in pl.values())
    print(f"  position {i}: {len(pl)} plans, {len(bad)} without convergence (in R8 "
          f"{sum(p['numerical_error_break'] for p in was.values())} stopped with an error and "
          f"{sum(p['not_converged'] for p in was.values())} reached the iteration limit); at most "
          f"{max(p['niter'] for p in pl.values())} iterations; largest relative marginal error {dev:.1e}")
    for v in ("released", "aligned"):
        w = q["weight_change_vs_as_run"][v]
        top = sorted(w, key=w.get, reverse=True)[:2]
        print(f"     {v:8s} change of a fused weight, relative norm: " + ", ".join(
            f"{k.split('.weight')[0]} {w[k]:.1e}" for k in top) + " (the two largest)")

print("\n== 4. position 6 with these plans, against R8")
for a in ARMS:
    q, new, old = S["stable"]["6"][f"eval_{a[6:]}"], D[f"{a}_stable_p6"], SEL[a][1][6]
    m, n = old.mean(1), new.mean(1)
    print(f"  {a}: gamma, loss change in R8, with the new plans, difference (nats)")
    for k, g in enumerate(grid):
        if g > 0:
            print(f"     {g:<7g} {m[k]:+.3e}  {n[k]:+.3e}  {n[k] - m[k]:+.1e}")
    k = int(np.abs(n - m).argmax())
    gs, jm = gate(q["records"], L0)
    print(f"     largest difference {abs(n - m)[k]:.2e} nats ({100 * abs(n - m)[k] / L0:.5f} % of L0) at gamma = {grid[k]:g}; "
          f"up to gamma = 0.1 {abs(n - m)[grid <= 0.1].max():.1e}; per batch {np.abs(new - old).max():.1e}")
    print(f"     selected gate {gs:g} (stored {q['gamma_star']:g}); smallest J {jm:+.5f}, in R8 "
          f"{gate(SEL[a][0]['records']['6'], L0)[1]:+.5f}; largest reduction {-n.min():.2e}, in R8 {-m.min():.2e}")

print("\n== 5. half_next (one half of the next block's seven projections, the norms of otdus_released), against otdus_released")
H = np.stack([D[f"half_next_p{i}"] for i in range(15)])
R = SEL[ARMS[0]][1]
d = np.abs(H.mean(2) - R.mean(2))
i, k = np.unravel_index(d.argmax(), d.shape)
Q = [S["half_next"][str(p)] for p in range(15)]
assert all(q["norms_equal_otdus_released"] and q["otdus_released_state_identical_r8"] for q in Q)
print(f"  {d[:, 1:].size} cells: the loss changes differ by at most {d.max():.2e} nats ({100 * d.max() / L0:.5f} % of L0; "
      f"position {i}, gamma {grid[k]:g}); without position {i} by at most {np.delete(d, i, 0).max():.1e}; per batch {np.abs(H - R).max():.1e}")
print("  largest per position: " + ", ".join(f"{p}: {x:.1e}" for p, x in enumerate(d.max(1))))
print(f"  gamma = 1, mean over the positions: {100 * H[:, -1].mean() / L0:+.4f} % and {100 * R[:, -1].mean() / L0:+.4f} % of L0")
sel = [gate(q["records"], L0) for q in Q]
i, g, dl = largest({p: q["records"] for p, q in enumerate(Q)})
print(f"  selected gate above 0 at {sum(s[0] > 0 for s in sel)} of 15 positions; smallest J {min(s[1] for s in sel):+.5f}; "
      f"largest reduction {-dl:.2e} nats ({-100 * dl / L0:.5f} %) at position {i}, gamma {g:g}")
rel = np.array([max(q["rel_change_vs_otdus_released"].values()) for q in Q])
print(f"  relative difference of a projection from otdus_released's: at most {rel.max():.1e}")
