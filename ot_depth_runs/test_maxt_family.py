"""Regression tests for the E5 family. Run python3 ot_depth_runs/test_maxt_family.py."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "review" / "stats"))
from multiplicity import fixed_e5_family


class TestFixedFamily(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "screen.npz"
        self.gates = np.array([0., .0001, .0003, .001, .003, .01, .03, .1])
        self.diffs = np.random.default_rng(11).normal(size=(35, 8, 25))
        self.diffs[:, 0] = 0

    def write(self, flags):
        np.savez(self.path, positions=np.arange(35), gammas=self.gates,
                 diffs=self.diffs, feasible=flags, sel_idx=np.zeros(35, dtype=int),
                 meta=json.dumps({"pool": "synthetic"}))

    def test_both_paths_ignore_flags(self):
        means = self.diffs.mean(-1)
        expected_labels = [(i, gate) for i in range(35) for gate in self.gates[1:]]
        reports = []
        for flags in (np.ones_like(means, dtype=bool), means <= 0, np.zeros_like(means, dtype=bool)):
            self.write(flags)
            labels, data = fixed_e5_family(self.path)
            self.assertEqual(labels, expected_labels)
            np.testing.assert_array_equal(data, self.diffs[:, 1:].reshape(245, 25))
            # A few draws exercise the full CLI, without estimating a scientific p-value.
            subprocess.run([sys.executable, str(ROOT / "run_maxt.py"), "--records",
                            str(self.path), "--out", str(self.folder), "--boot", "50"],
                           check=True, stdout=subprocess.DEVNULL)
            report = json.loads((self.folder / "maxt_report.json").read_text())["maxt"][0]
            self.assertEqual(report["n_cells_tested"], 245)
            reports.append(report)
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[0], reports[2])

    def test_incomplete_fixed_grid_is_rejected(self):
        self.gates[-1] = 0.2
        self.write(self.diffs.mean(-1) <= 0)
        with self.assertRaisesRegex(ValueError, "fixed E5 grid"):
            fixed_e5_family(self.path)


if __name__ == "__main__":
    unittest.main()
