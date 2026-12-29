#!/usr/bin/env python3
"""Power and false-positive rate of the accuracy rule of E6a, computed exactly.

The model and the rule are those of power_sim_e6a.py, which draws 20,000 trials
per setting and replaces the bootstrap interval of the confirmation by its
normal approximation. Neither is needed:

  Counts. The rule depends on a half only through U and V, the numbers of
  answers gained and lost. They are sums over the tasks of multinomial counts
  with cell probabilities (D + Delta_t)/2 and (D - Delta_t)/2, so their joint
  distribution is a convolution (taken with a discrete Fourier transform). The
  two halves are independent.

  Interval. The code (bootstrap_ci in otbli/otbli/metrics.py) takes the
  percentile interval of 10,000 resamples. Given U and V, a resample has mean
  at or below zero with a probability p* that is a sum of binomial terms, so
  for resamples drawn afresh the number of such resamples is Bin(10,000, p*).
  The lower end, the linear 2.5% quantile of the 10,000 means, is at or below
  zero if that number exceeds 250 and above zero otherwise. (The one exception
  is a gap of at least 40/n between the 250th and the 251st smallest mean; its
  probability is negligible.)

Two simplifications, which power_fixed_seed.py removes: the code draws the
resamples with a fixed seed, and it takes the base accuracy A0 of the selection
threshold from the half at hand, which is held here at its measured value.

The values with the normal approximation are kept next to the exact ones
(p_conf_normal, power_normal); power_sim_e6a.json estimates them.

Usage: python3 power_exact_e6a.py <otbli/results> <output.json>
"""
import json
import sys

import numpy as np
from scipy import stats

RES, OUT = sys.argv[1:3]
REL, DELTA, LAM_EFF, EPS_EFF = 0.088, 0.01, 0.05, 0.10
B, Z = 10000, 1.959964
M = 420  # counts above M have probability below 1e-12 at every setting


def load(model):
    d = json.load(open(f"{RES}/task_gate_{model}.json"))
    n = np.array([d["per_task_baseline"][t]["n"] for t in d["tasks"]])
    a0 = np.array([d["per_task_baseline"][t]["acc"] for t in d["tasks"]])
    bigbench = np.array([t.startswith("bigbench") for t in d["tasks"]])
    n_sel = np.array([int(round(0.5 * k)) for k in n])  # split_questions
    assert n_sel.sum() == d["n_sel"] and (n - n_sel).sum() == d["n_conf"]
    D1 = [float((np.array(sb["paired"]["1.0"]) != 0).mean()) for sb in d["stage_b"]]
    ceff = max(sb["eff"]["C_eff"] for sb in d["stage_b"])
    return n_sel, n - n_sel, a0, bigbench, D1, ceff, d["A0_sel"]


def distribution(n_t, a0, gain, D):
    """P(U = u, V = v) for u, v < M."""
    D = np.maximum(D, np.abs(gain))  # discordance cannot be below |gain|
    up = (1 - a0) * np.clip((D + gain) / (2 * (1 - a0)), 0, 1)
    down = a0 * np.clip((D - gain) / (2 * a0), 0, 1)
    w = np.exp(-2j * np.pi * np.arange(2 * M) / (2 * M))
    F = np.ones((2 * M, M + 1), dtype=complex)
    for k, p, q in zip(n_t, up, down):
        F *= (1 - p - q + p * w[:, None] + q * w[None, : M + 1]) ** int(k)
    P = np.maximum(np.fft.irfft2(F, s=(2 * M, 2 * M))[:M, :M], 0)
    assert abs(P.sum() - 1) < 1e-10
    return P


def p_at_or_below_zero(u, v, n):
    """Probability that a resample of n answers, u gained and v lost, has mean <= 0."""
    k = np.arange(n + 1)
    pk = stats.binom.pmf(k, n, (u + v) / n)  # changed answers in the resample
    keep = pk > 1e-18
    return float((pk[keep] * stats.binom.cdf(k[keep] // 2, k[keep], u / (u + v))).sum())


def confirmation(n):
    """P(confirmed | U = u, V = v): the rule of the code, its normal approximation, the McNemar variant."""
    u, v = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
    mean = (u - v) / n
    lo = mean - Z * np.sqrt(((u + v) / n - mean**2) / (n - 1))
    material = u - v > DELTA * n
    normal = np.where(material & (lo > 0), 1.0, 0.0)
    rule = normal.copy()
    for i, j in zip(*np.where(material & (np.abs(lo) < 0.012))):  # elsewhere the interval is far from zero
        rule[i, j] = stats.binom.cdf(250, B, p_at_or_below_zero(i, j, n))
    mcnemar = material & (stats.binom.sf(u - 1, u + v, 0.5) < 0.05)  # one-sided exact
    return u - v, rule, normal, mcnemar


out = {"settings": dict(rel=REL, delta=DELTA, lam_eff=LAM_EFF, eps_eff=EPS_EFF, resamples=B)}
for model in ["pythia-410m", "pythia-1b"]:
    n_sel, n_conf, a0, bigbench, D1, ceff, A0_sel = load(model)
    thr = max(DELTA, A0_sel * LAM_EFF * ceff / EPS_EFF)
    diff, rule, normal, mcnemar = confirmation(int(n_conf.sum()))
    gains = {"S1": np.where(bigbench, REL * a0, 0.0), "S2": REL * a0, "null": np.zeros_like(a0)}
    D_emp = float(np.mean(D1))
    rec = dict(n_sel=int(n_sel.sum()), n_conf=int(n_conf.sum()), A0_sel=A0_sel, Ceff=ceff, D_gamma1=D1,
               D_emp=D_emp, thr_sel=thr, results={})
    print(f"== {model}: {rec['n_sel']} selection and {rec['n_conf']} confirmation questions, D(gamma=1) = {D_emp:.4f}, "
          f"selection threshold {100 * thr:.2f} points")
    for D in [D_emp, 0.05, 0.10, 0.15, 0.20]:
        r = {}
        for s, gain in gains.items():
            retained = distribution(n_sel, a0, gain, D)[diff > thr * n_sel.sum()].sum()
            P = distribution(n_conf, a0, gain, D)
            confirmed, by_normal, by_mcnemar = [(P * x).sum() for x in (rule, normal, mcnemar)]
            r[s] = {k: float(x) for k, x in dict(p_sel=retained, p_conf=confirmed, power=retained * confirmed,
                                                 p_conf_normal=by_normal, power_normal=retained * by_normal,
                                                 power_mcnemar=retained * by_mcnemar).items()}
        rec["results"][f"D={D:.3f}"] = r
        print(f"   D={D:.3f}: S1 {r['S1']['power']:.4f} = {r['S1']['p_sel']:.4f} x {r['S1']['p_conf']:.4f} "
              f"(normal {r['S1']['power_normal']:.4f}, McNemar {r['S1']['power_mcnemar']:.4f}) | S2 {r['S2']['power']:.4f} | "
              f"no gain {r['null']['power']:.4f}, "
              f"confirmation half alone {r['null']['p_conf']:.4f}")
    out[model] = rec
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
