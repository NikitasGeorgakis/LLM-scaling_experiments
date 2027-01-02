"""Reproduce the six position correlations in Appendix D.8.

Run with ot_depth_runs as the argument. Use the same 23 positions at
gamma = 0.1 for each final Pythia model. This is a descriptive check.
The archived screen CSVs preserve the ranks at the precision required
for the reported correlations.
"""
import argparse
import csv
from math import isfinite
from pathlib import Path

from scipy.stats import spearmanr


def profile(path):
    by_position = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if float(row["gamma"]) != 0.1:
                continue
            i, change = int(row["position"]), float(row["dL"])
            if i in by_position or not isfinite(change):
                raise ValueError(f"{path}: duplicate position or invalid loss at {i}")
            by_position[i] = change
    if set(by_position) != set(range(23)):
        raise ValueError(f"{path}: expected positions 0 through 22")
    return [by_position[i] for i in range(23)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ot_depth_runs", type=Path)
    folder = parser.parse_args().ot_depth_runs / "results"
    for size, reported in (("410m", ("0.83", "0.40", "0.45")),
                           ("1.4b", ("0.72", "0.32", "0.19"))):
        values = {
            "A": profile(folder / f"E2/e2_pythia-{size}.csv"),
            "D": profile(folder / f"R4b/r4b_e2_pythia-{size}_D.csv"),
            "H": profile(folder / f"R4/r4_e2_pythia-{size}.csv"),
        }
        for (u, v), target in zip(("DH", "DA", "HA"), reported):
            rho = spearmanr(values[u], values[v])[0]
            print(f"Pythia-{size}, {u} vs {v}: Spearman rho = {rho:.2f} (23 positions)")
            if f"{rho:.2f}" != target:
                raise ValueError(f"Expected {target} for Pythia-{size} on {u} vs {v}")


if __name__ == "__main__":
    main()
