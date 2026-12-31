"""Appendix F.2. Reproduce the paired confirmation intervals and assess seed sensitivity.

Run python3 reference_intervals.py <repository root> with NumPy and SciPy.
Requires only the archived GPT-2 comparison, or its reduced numerical extract.
The seeds are repeated numerical integrations on the same data. Their agreement
rate does not estimate a population probability or correct for selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from scipy.fft import rfft, irfft, next_fast_len


def interval(d, seed):
    draws = np.random.default_rng(seed).integers(0, d.size, size=(10_000, d.size))
    return np.quantile(d[draws].mean(axis=1), [.025, .975], method='linear')


def percentile_by_convolution(d):
    """Inverse CDF for the conditional iid bootstrap, up to FFT roundoff.

    These stored differences are multiples of 2**-23 nats. Work on that
    lattice and zero-pad beyond the largest possible sum to prevent aliasing.
    Memory requirement is about 0.5 GB for this 40-batch series.
    """
    n = d.size
    x = np.rint(d * 2**23).astype(np.int64)
    np.testing.assert_array_equal(x / 2**23, d)
    lo = int(x.min())
    pmf = np.bincount(x - lo) / n
    length = n * (len(pmf) - 1) + 1
    size = next_fast_len(length, real=True)
    f = rfft(pmf, n=size)
    f **= n
    mass = irfft(f, n=size)[:length]
    if abs(mass.sum() - 1) > 1e-10 or -mass[mass < 0].sum() > 1e-10:
        raise ArithmeticError("Check convolution roundoff")
    np.maximum(mass, 0, out=mass)
    mass /= mass.sum()
    np.cumsum(mass, out=mass)
    i = np.searchsorted(mass, .975)
    if not i or not (mass[i - 1] + 1e-10 < .975 < mass[i] - 1e-10):
        raise ArithmeticError("Quantile unresolved at this precision")
    return (i + n * lo) / (n * 2**23)


def audit(root):
    directory = root / 'otbli/results/gpt2_baseline_comparison'
    rows = json.loads((directory / 'gpt2_fixed_position_baseline_comparison.json').read_text())['results']
    if len(rows) != 10 or len({x['method'] for x in rows}) != 10:
        raise ValueError('Expected ten records including five random seeds')
    pos = 0
    printed = {'copy_next', 'hard_ot_midpoint', 'barycenter', 'naive_average',
               'random_native_s0', 'copy_prev'}
    passing = set()
    for row in rows:
        name = row['method']
        d = np.asarray(row['paired_confirmation'], dtype=float)
        if d.shape != (40,) or not np.isfinite(d).all():
            raise ValueError(f'Bad confirmation series for {name}')
        ci = interval(d, 99)
        np.testing.assert_allclose(ci, row['confirmation_ci'], rtol=0, atol=1e-15)
        np.testing.assert_allclose(d.mean(), row['confirmation_dL'], rtol=0, atol=1e-15)
        if row['selected_gamma'] == 0:
            np.testing.assert_array_equal(d, np.zeros_like(d))
            continue
        pos += 1
        p = student.cdf(d.mean() / (d.std(ddof=1) / np.sqrt(d.size)), d.size-1)
        np.testing.assert_allclose(p, row['confirmation_p_one_sided'], rtol=0, atol=1e-12)
        if d.mean() < -0.001 and ci[1] < 0:
            passing.add(name)
        print(f'{name}  mean={d.mean():+.9f}  CI=[{ci[0]:+.9f},{ci[1]:+.9f}]  p={p:.6f}')
        if name == 'barycenter':
            print(f"  Conditional 97.5th percentile by convolution: {percentile_by_convolution(d):+.9e} nats")
            ends = np.array([interval(d, s)[1] for s in range(100)])
            print(f'  Seeds 0 to 99, negative upper endpoints: {np.sum(ends<0)}/100')
            print(f'  Range of upper endpoints: [{ends.min():+.9f},{ends.max():+.9f}] nats')
    if pos != 7 or passing != {'copy_next', 'hard_ot_midpoint', 'barycenter'}:
        raise ValueError('Unexpected positive-gate count or loss verdicts')
    print(f'Printed rows meeting both loss criteria at seed 99: {len(printed & passing)}/6')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    audit(parser.parse_args().repo)
