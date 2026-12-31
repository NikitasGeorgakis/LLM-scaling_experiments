#!/usr/bin/env python3
"""Numerical power and false-positive rates for a fixed E6a candidate.

The historical filename refers to summing over the count distribution.
The calculation assumes independent questions, independent halves and
one feasible candidate. It does not model the search across candidates.

Counts. U and V are the numbers of answers gained and lost. For task t,
the model uses discordance max(D, abs(gain_t)) and clips conditional
probabilities to [0, 1]. The joint count distribution is computed by FFT
convolution on a finite grid and restricted to 0 <= U,V < 420. The mass
check is numerical.

Confirmation. The lower percentile endpoint uses 10,000 bootstrap means.
With fresh draws the number of nonpositive means is Bin(10,000, p*).
We approximate a positive endpoint by at most 250 nonpositive draws,
ignoring the interpolation edge case at 250. For material gains with
abs(normal lower endpoint) < 0.012 we sum binomial terms for p*, omitting
masses <= 1e-18. Elsewhere we keep the normal decision. The normal-only
and one-sided McNemar alternatives are reported separately.

The selection threshold holds A0 at the measured value. For S1 at the
measured discordance, power_fixed_seed.py simulates a varying selection
baseline and a fixed bootstrap seed. The simulation in power_sim_e6a.py
uses a normal approximation to the interval.

Usage: python3 power_exact_e6a.py <otbli/results> <output.json>
"""
import json
import sys

import numpy as np
from scipy import stats

RES, OUT = sys.argv[1:3]
REL, DELTA, LAM_EFF, EPS_EFF = 0.088, 0.01, 0.05, 0.10
B, Z = 10000, 1.959964
M = 420  # keep counts 0 through M-1 on each axis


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
    """Numerical joint count probabilities for 0 <= u, v < M."""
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
    """Approximate the probability of a nonpositive bootstrap mean given u and v."""
    k = np.arange(n + 1)
    pk = stats.binom.pmf(k, n, (u + v) / n)  # changed answers in the resample
    keep = pk > 1e-18
    return float((pk[keep] * stats.binom.cdf(k[keep] // 2, k[keep], u / (u + v))).sum())


def confirmation(n):
    """Conditional confirmation estimates for the bootstrap, normal and McNemar rules."""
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
    # Preserve the historical thr_sel field. Enforce equivalence on the
    # attainable gain lattice, then apply the full guarded threshold.
    protocol = max(DELTA, (abs(A0_sel) + 1e-8) * LAM_EFF * ceff / EPS_EFF)
    if np.floor(thr * n_sel.sum()) != np.floor(protocol * n_sel.sum()):
        raise ValueError("Archived threshold differs on attainable gains")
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
            retained = distribution(n_sel, a0, gain, D)[diff > protocol * n_sel.sum()].sum()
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
