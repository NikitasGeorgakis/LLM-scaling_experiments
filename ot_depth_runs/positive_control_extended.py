#!/usr/bin/env python3
"""Positive control with the values of the extended pipeline (counterpart of positive_control.py).

Same procedure and the same production function, otdepth.select_gamma(); only the values held
constant differ. positive_control.py holds KL, D_rep and C_eff at the values of the reference
pipeline (C_eff = 0.0255). Here they are those of the extended pipeline for the same candidate:
the barycenter at GPT-2 Large (F12,F13), position 11, gamma = 0.1, pool A. KL, D_rep and L0 are those
stored by R5 (runs/r5_locked_gpt2/records_barycenter.json inside review/r345/r345_results.tgz; copied
from that file, rounded to the digits below, L0 from its gamma = 0.0 record); C_eff is that of
results/ceff.csv.

No GPU and no model: select_gamma() is pure decision logic. Run from ot_depth_runs/ with the venv
active (torch must be importable because otdepth imports it), or pass the two package directories:
    python3 positive_control_extended.py [OT_DEPTH_RUNS_DIR OTBLI_DIR]
Without arguments the otbli package is taken from ../otbli in this repository, or else from ~/otbli.
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
otd = sys.argv[1] if len(sys.argv) > 1 else here
if len(sys.argv) > 2:
    otbli = sys.argv[2]
elif os.path.exists(os.path.join(here, "..", "otbli", "otbli", "config.py")):
    otbli = os.path.join(here, "..", "otbli")
else:
    otbli = os.path.expanduser("~/otbli")
sys.path.insert(0, otbli)
sys.path.insert(0, otd)
sys.path.insert(0, os.path.join(here, "results"))

import otdepth as od  # noqa: E402
from ceff import CEFF as TABLE  # noqa: E402

cfg = od._paper_gate_config()

# R5, records_barycenter.json, gamma = 0.1 (GPT-2 Large, position 11, pool A)
L0 = 3.0336741
KL, REP, CEFF = 4.260e-04, 1.274e-04, TABLE["gpt2-large"]
GAMMA = 0.1
MEASURED_DL = -0.0027073


def verdict(dl):
    records = {
        "0.0": {"gamma": 0.0, "loss": L0, "dL_raw": 0.0, "KL": 0.0, "rep": 0.0,
                "Ceff": 0.0, "feasible": True},
        "0.1": {"gamma": GAMMA, "loss": L0 + dl, "dL_raw": dl,
                "KL": KL, "rep": REP, "Ceff": CEFF, "feasible": True},
    }
    return od.select_gamma(records)[0]


print("held constant: KL=%.3e  D_rep=%.3e  C_eff=%.7f  L0=%.7f  gamma=%.1f" % (KL, REP, CEFF, L0, GAMMA))
print("constants: lam_KL=%g lam_rep=%g lam_eff=%g lam_gamma=%g eps_KL=%g eps_rep=%g eps_eff=%g delta=%g"
      % (cfg.lam_KL, cfg.lam_rep, cfg.lam_eff, cfg.lam_gamma, cfg.eps_KL, cfg.eps_rep, cfg.eps_eff, cfg.delta))
print()
print("PART 1: sweep")
print("%20s %10s %8s" % ("injected dL (nats)", "% of L0", "gamma*"))
for dl in [-2e-4, -5e-4, -1e-3, -2e-3, MEASURED_DL, -5e-3, -1e-2, -2e-2, -3e-2, -3.5e-2,
           -4e-2, -4.2e-2, -4.5e-2, -5e-2, -1e-1]:
    tag = "  <- measured" if dl == MEASURED_DL else ""
    print("%20.4e %9.2f%% %8g%s" % (dl, 100 * dl / L0, verdict(dl), tag))

print()
print("PART 2: crossover by bisection")
lo, hi = -0.06, -0.02          # lo is retained, hi is not
assert verdict(lo) > 0 and verdict(hi) == 0
for _ in range(60):
    mid = (lo + hi) / 2
    if verdict(mid) > 0:
        lo = mid
    else:
        hi = mid
print("crossover at dL = %.5f nats (%.3f%% of L0)" % (lo, 100 * lo / L0))

print()
print("PART 3: closed form")
t_kl = cfg.lam_KL * KL / cfg.eps_KL
t_rep = cfg.lam_rep * REP / cfg.eps_rep
t_eff = cfg.lam_eff * CEFF / cfg.eps_eff
t_g = cfg.lam_gamma * GAMMA * GAMMA
tot = t_kl + t_rep + t_eff + t_g
print("penalties at gamma=0.1: KL %.6f  drift %.6f  efficiency %.6f  gamma^2 %.6f  sum %.6f"
      % (t_kl, t_rep, t_eff, t_g, tot))
print("efficiency share of the sum: %.1f%%" % (100 * t_eff / tot))
print("KL + drift: %.6f" % (t_kl + t_rep))
print("break-even dL = -sum * L0 = %.5f nats (%.3f%% of L0)" % (-tot * L0, -100 * tot))
print("measured dL / break-even: %.3f  (shortfall %.2fx)" % (MEASURED_DL / (-tot * L0), (-tot * L0) / MEASURED_DL))
