#!/usr/bin/env python3
"""Would the two stages of R11-R13 have found the best cell of the screens that ran the full grid everywhere?

usage, from ot_depth_runs/: python3 -I review/r11/check_two_stage.py results

R11-R13 run gamma = 0.01, 0.03 and 0.1 at every position and gamma = 0.2, 0.5 and 1 only at the three positions with
the lowest first-stage minimum of the mean loss change (none if every minimum is >= 0; review/r11/PLAN.md). The same
rule is applied here to the 44 screens that had the full grid at every position before R11-R13, from their per-cell
files, and its best cell (largest reduction within the KL and drift tolerances) is compared with that of the full
grid. A screen may be spread over several runs; cells that two runs hold must agree. Pythia-410m at its final
checkpoint on pool H was screened twice, with identical results, and counts once.
"""
import csv
import os
import sys

RESULTS = sys.argv[1]
FIRST, SECOND = (0.01, 0.03, 0.1), (0.2, 0.5, 1.0)
STEPS = (512, 1000, 2000, 4000, 8000, 16000, 32000, 64000)
SIZES = ("410m", "1b", "1.4b", "2.8b")

screens = {
    "GPT-2 Large, A, hard_ot": ("E3/e3_hard_ot", "R2/r2_e3_hard_ot", "R5/r5_hard_ot", "R10/gpt2-large_hard_ot"),
    "GPT-2 Large, A, barycenter": ("E5/e5_poolA", "R2/r2_e5_poolA", "R5/r5_barycenter", "R10/gpt2-large_barycenter"),
    "GPT-2 Large, H, barycenter": ("R4b/r4b_gpt2_bary_H",),
    "Pythia-410m, A, barycenter": ("R3/r3_prereg410m_step143000",),
    "Llama-3.2-1B, FineWeb-Edu, hard_ot": ("R10/llama-3.2-1b_hard_ot",),
}
for m in SIZES:
    screens[f"Pythia-{m}, A, hard_ot"] = (f"R10/pythia-{m}_hard_ot",)
    screens[f"Pythia-{m}, H, barycenter"] = (f"R4/r4_e2_pythia-{m}",)
for m in SIZES[1:]:
    screens[f"Pythia-{m}, A, barycenter"] = (f"E2/e2_pythia-{m}", f"R2/r2_e2_pythia-{m}", f"R10/pythia-{m}_barycenter")
for m in ("410m", "1.4b"):
    screens[f"Pythia-{m}, D, barycenter"] = (f"R4b/r4b_e2_pythia-{m}_D",)
for s in STEPS:
    screens[f"Pythia-410m step {s}, A, barycenter"] = (f"R3/r3_prereg410m_step{s}",)
    screens[f"Pythia-410m step {s}, H, barycenter"] = (f"R4/r4_prereg410m_step{s}",)
for c in ("barycenter", "naive", "copy_next", "otdus_released", "otdus_aligned"):
    screens[f"Llama-3.2-1B, FineWeb-Edu, {c}"] = (f"R8/fwe_sel_{'otdus' if c.startswith('otdus') else 'ours'}_{c}",)
    screens[f"Llama-3.2-1B, H, {c}"] = (f"R8/pile_H_{c}",)


def read(files):
    """(position, gamma) -> loss change in nats, in % of L0, within the tolerances with a lower loss"""
    out = {}
    for name in files:
        for r in csv.DictReader(open(os.path.join(RESULTS, name + ".csv"))):
            if r.get("grid", "grid") != "grid":
                continue                                    # refinement gates
            k = int(r["position"]), float(r["gamma"])
            v = float(r["dL"]), float(r["dL_pct_of_L0"]), r["feasible"] == "1"
            assert k not in out or abs(out[k][0] - v[0]) < 2e-6, (name, k)
            out.setdefault(k, v)
    return out


def best(cells):
    """the largest reduction; ties to the smaller gamma, then position"""
    return min((dl, g, p, pct) for (p, g), (dl, pct, ok) in cells.items() if ok)


found = high = 0
for name, files in screens.items():
    c = read(files)
    positions = sorted({p for p, _ in c})
    assert all((p, g) in c for p in positions for g in FIRST + SECOND), name
    low = sorted((min(c[p, g][0] for g in FIRST), p) for p in positions)
    second = {p for _, p in low[:3]} if low[0][0] < 0 else set()
    full, two = best(c), best({(p, g): v for (p, g), v in c.items()
                               if g in FIRST or g in SECOND and p in second})
    high += full[1] >= 0.01
    if full == two:
        found += 1
    else:
        print(f"{name}: best cell ({full[2]}, {full[1]:g}), {full[3]:.5f} % of L0; "
              f"the two stages find ({two[2]}, {two[1]:g}), {two[3]:.5f} %")
print(f"{len(screens)} screens with the full grid at every position: the best cell lies at gamma >= 0.01 in {high}; "
      f"the two stages find it in {found}")
