#!/usr/bin/env python3
"""The two simplifications of power_exact_e6a.py, removed one at a time by simulation.

power_exact_e6a.py gives the probability that the accuracy rule of E6a retains
and confirms a gain (scenario S1, answers changing as often as measured at
gamma = 1). It treats the resamples of the confirmation interval as drawn
afresh for every set of answers, and it holds the base accuracy A0 in the
threshold of the selection at its measured value. The code does neither: it
calls bootstrap_ci(d, 10000, seed=99), so the resamples are the same for every
set of answers, and it takes A0 from the selection half at hand.

  Seed. Confirmation halves are drawn from the model question by question, in
  the sorted task order used by otbli/otbli/tasks.py, with sorted indices
  within each half. Near the boundary, compare the decision for seed 99
  to the estimated probability with fresh resamples. Assume zero change
  within 1e-7 of either endpoint of the probability scale. Add the mean
  paired change to the numerical probability of confirmation.

  A0. Selection halves are drawn task by task: base answers that are correct,
  then answers lost among them and gained among the others. The gain is
  compared with the threshold for the measured A0 and for the A0 of that half.

Usage: python3 power_fixed_seed.py <otbli/results> <power_exact_e6a.json> [sets of answers, default 1000000]
"""
import json
import sys

import numpy as np
from scipy import stats

RES, EXACT = sys.argv[1:3]
SETS = int(sys.argv[3]) if len(sys.argv) > 3 else 1_000_000
REL, DELTA, LAM_EFF, EPS_EFF, B = 0.088, 0.01, 0.05, 0.10, 10000
EPS_L = 1e-8
exact = json.load(open(EXACT))


def p_at_or_below_zero(u, v, n):
    """Probability that a resample of n answers, u gained and v lost, has mean <= 0."""
    k = np.arange(n + 1)
    pk = stats.binom.pmf(k, n, (u + v) / n)
    keep = pk > 1e-18
    return float((pk[keep] * stats.binom.cdf(k[keep] // 2, k[keep], u / (u + v))).sum())


def seed_effect(n_conf, up, down, rng):
    """Mean difference, and its standard error, between the decision with seed 99 and its probability with fresh resamples."""
    task = np.repeat(np.arange(len(n_conf)), n_conf)
    n = len(task)
    up, down = up[task], down[task]
    draws = np.random.default_rng(99).integers(0, n, size=(B, n))  # as in otbli/otbli/metrics.py
    counts = np.zeros((B, n), dtype=np.float32)
    np.add.at(counts, (np.repeat(np.arange(B), n), draws.ravel()), 1.0)
    prob, diff, close = {}, [], 0
    for start in range(0, SETS, 20000):
        x = rng.random((min(20000, SETS - start), n))
        gained, lost = x < up, x > 1 - down
        u, v = gained.sum(1), lost.sum(1)
        P = np.zeros(len(x))
        for q in np.flatnonzero(u - v > DELTA * n):
            key = (int(u[q]), int(v[q]))
            if key not in prob:
                prob[key] = float(stats.binom.cdf(B // 40, B, p_at_or_below_zero(*key, n)))
            P[q] = prob[key]
        decision = P.copy()
        open_ = np.flatnonzero((P > 1e-7) & (P < 1 - 1e-7))  # elsewhere the interval is far from zero
        for s in range(0, len(open_), 2000):
            y = open_[s:s + 2000]
            means = counts @ (gained[y].astype(np.float32) - lost[y].astype(np.float32)).T / n
            decision[y] = np.quantile(means, 0.025, axis=0) > 0
        close += len(open_)
        diff.append(decision - P)
    diff = np.concatenate(diff)
    return diff.mean(), diff.std() / np.sqrt(SETS), close


def retention(n_sel, a0, up, down, ceff, A0_sel, rng):
    """P(retained) with the measured A0 in the threshold and with the A0 of each simulated half."""
    right = np.stack([rng.binomial(k, p, SETS) for k, p in zip(n_sel, a0)])
    lost = np.stack([rng.binomial(r, q / p) for r, q, p in zip(right, down, a0)])
    gained = np.stack([rng.binomial(k - r, q / (1 - p)) for k, r, q, p in zip(n_sel, right, up, a0)])
    n = n_sel.sum()
    gain = (gained.sum(0) - lost.sum(0)) / n
    A0 = right.sum(0) / n
    c = LAM_EFF * ceff / EPS_EFF
    measured = gain > max(DELTA, c * (A0_sel + EPS_L))
    drawn = gain > np.maximum(DELTA, c * (A0 + EPS_L))
    return measured.mean(), drawn.mean(), A0.mean(), A0.std()


for model in ["pythia-410m", "pythia-1b"]:
    d = json.load(open(f"{RES}/task_gate_{model}.json"))
    # Bootstrap indices refer to specific questions once seed 99 is fixed.
    names = sorted(d["tasks"])  # flatten() and split_questions()
    base = [d["per_task_baseline"][t] for t in names]
    n_t, a0 = np.array([t["n"] for t in base]), np.array([t["acc"] for t in base])
    n_sel = np.array([int(round(0.5 * k)) for k in n_t])  # split_questions
    n_conf = n_t - n_sel
    assert n_sel.sum() == d["n_sel"] and n_conf.sum() == d["n_conf"]
    r = exact[model]
    D, S1 = r["D_emp"], r["results"][f"D={r['D_emp']:.3f}"]["S1"]
    gain = np.where([t.startswith("bigbench") for t in names], REL * a0, 0.0)
    up, down = (D + gain) / 2, (D - gain) / 2
    assert (up < 1 - a0).all() and (down < a0).all() and (down > 0).all()
    rng = np.random.default_rng(20261228)
    e, se, close = seed_effect(n_conf, up, down, rng)
    measured, drawn, A0_mean, A0_sd = retention(n_sel, a0, up, down, r["Ceff"], r["A0_sel"], rng)
    print(f"{model}: S1, D = {D:.4f}, {SETS} sets of answers")
    print(f"  fresh draws:                retained {S1['p_sel']:.4f}, confirmed {S1['p_conf']:.4f}, both {S1['power']:.4f}")
    print(f"  resamples of seed 99:       confirmed {S1['p_conf'] + e:.4f} (difference {1e4 * e:+.2f}e-4, standard error "
          f"{1e4 * se:.2f}e-4; {close} sets with an uncertain decision), both {S1['p_sel'] * (S1['p_conf'] + e):.4f}")
    print(f"  A0 measured, {100 * r['A0_sel']:.2f}%:       retained {measured:.4f} (simulated)")
    print(f"  A0 of each simulated half:  {100 * A0_mean:.2f}% on average (standard deviation {100 * A0_sd:.2f}), "
          f"retained {drawn:.4f}, both {drawn * S1['p_conf']:.4f}, with seed 99 {drawn * (S1['p_conf'] + e):.4f}")
