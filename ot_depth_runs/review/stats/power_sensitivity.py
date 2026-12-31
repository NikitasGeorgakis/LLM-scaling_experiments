#!/usr/bin/env python3
"""Appendix F.3. Numerical power for one hypothetical feasible copy (E6a, S1).

Run python3 power_sensitivity.py /path/to/ot_depth_runs with NumPy and SciPy.
Reads the two task_gate files under the sibling otbli/results directory and
the archived uniform-rate calculations in review/stats/power_exact_e6a.json.

The count and confirmation calculations below adapt power_exact_e6a.py.
As there, questions and halves are independent, selection uses the measured
base accuracy and confirmation models fresh resampling. This is not the
power of a search over blocks or gates. No benchmark is re-evaluated.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

M, B = 420, 10_000
MARGIN, REL = 0.01, 0.088


def distribution(counts, accuracy, gain, discordance):
    """Joint probabilities for answers gained and lost, truncated to u,v < M."""
    p, q = (discordance + gain) / 2, (discordance - gain) / 2
    if not ((0 <= p) & (p <= 1 - accuracy) & (0 <= q) & (q <= accuracy)).all():
        raise ValueError("Incompatible gain, discordance and baseline accuracy")
    w = np.exp(-2j * np.pi * np.arange(2 * M) / (2 * M))
    f = np.ones((2 * M, M + 1), dtype=complex)
    for k, up, down in zip(counts, p, q):
        f *= (1 - up - down + up * w[:, None] + down * w[None, :M+1]) ** int(k)
    prob = np.maximum(np.fft.irfft2(f, s=(2 * M, 2 * M))[:M, :M], 0)
    if abs(prob.sum() - 1) >= 1e-10:
        raise ValueError("Check the truncation of the joint count distribution")
    return prob


def confirmation(n):
    """Numerical confirmation probability conditional on the gain/loss counts."""
    u, v = np.indices((M, M))
    mean = (u - v) / n
    material = mean > MARGIN
    lo = mean - 1.959964 * np.sqrt(((u + v) / n - mean**2) / (n - 1))
    rule = (material & (lo > 0)).astype(float)
    # Use the normal decision away from the boundary, as in power_exact_e6a.py.
    k = np.arange(n + 1)
    for i, j in zip(*np.where(material & (np.abs(lo) < 0.012))):
        # K counts changed answers in a bootstrap draw. The gain is nonpositive
        # if at most floor(K/2) of those changes are improvements.
        mass = binom.pmf(k, n, (i + j) / n)
        keep = mass > 1e-18
        tail = mass[keep] @ binom.cdf(k[keep] // 2, k[keep], i / (i + j))
        # At most 250 nonpositive draws approximates the interpolated quantile rule.
        rule[i, j] = binom.cdf(B // 40, B, tail)
    return u - v, rule


def check(root, model, archived, diff, rule):
    path = root.parent / "otbli" / "results" / f"task_gate_{model}.json"
    d = json.loads(path.read_text())
    # otbli/otbli/tasks.py sorts task names in flatten(), then returns sorted
    # selection indices in split_questions(). The JSON task list is not sorted.
    names = sorted(d["tasks"])
    base = [d["per_task_baseline"][t] for t in names]
    n = np.array([t["n"] for t in base])
    acc = np.array([t["acc"] for t in base])
    sel = np.array([round(int(k) * 0.5) for k in n])
    conf = n - sel
    if (sel.sum(), conf.sum()) != (1385, 1386) or (d["n_sel"], d["n_conf"]) != (1385, 1386):
        raise ValueError("Unexpected E6a task split")
    paired = np.array([b["paired"]["1.0"] for b in d["stage_b"]])
    if paired.shape != (2, 1385) or not np.isin(paired, [-1, 0, 1]).all():
        raise ValueError("Expected two paired binary-accuracy difference vectors")
    changed = (paired != 0).mean(axis=0)
    by_task = np.array([a.mean() for a in np.split(changed, sel.cumsum()[:-1])])
    pooled = changed.mean()
    np.testing.assert_allclose(np.average(by_task, weights=sel), pooled, atol=1e-14, rtol=0)
    gain = np.array([REL * a if t.startswith("bigbench") else 0.0 for t, a in zip(names, acc)])
    ceff = max(b["eff"]["C_eff"] for b in d["stage_b"])
    threshold = max(MARGIN, 0.5 * ceff * (abs(d["A0_sel"]) + 1e-8))
    print(f"{model}  selection threshold {100*threshold:.4f} percentage points")
    print(f"  Measured discordance by task: {100*by_task.min():.1f}% to {100*by_task.max():.1f}%")
    for name, rate in [("pooled", pooled), ("uniform 20%", 0.20), ("by task", by_task)]:
        # A net gain cannot exceed the fraction of changed answers.
        discordance = np.maximum(rate, gain)
        selection = distribution(sel, acc, gain, discordance)[diff > threshold * sel.sum()].sum()
        confirmation_p = (distribution(conf, acc, gain, discordance) * rule).sum()
        power = selection * confirmation_p
        if name != "by task":
            ref = archived["results"][f"D={rate:.3f}"]["S1"]
            np.testing.assert_allclose([selection, confirmation_p, power],
                                       [ref["p_sel"], ref["p_conf"], ref["power"]], atol=1e-10, rtol=0)
        total = np.average(discordance, weights=sel)
        print(f"  {name:11}  D_sel={100*total:.5f}%  select={selection:.6f}  "
              f"confirm={confirmation_p:.6f}  both={power:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="path to ot_depth_runs")
    root = parser.parse_args().root.resolve()
    if (root / "ot_depth_runs").is_dir():
        root /= "ot_depth_runs"
    reference = json.loads((root / "review/stats/power_exact_e6a.json").read_text())
    diff, rule = confirmation(1386)
    for model in ("pythia-410m", "pythia-1b"):
        check(root, model, reference[model], diff, rule)
