"""CPU regression checks for the reference comparison, including archived inputs.

Run from the repository root with
    python3 otbli/tests/test_confirmation_drift.py -v
No pretrained model, tokenizer or corpus is needed.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_gpt2_baseline_comparison as comparison


class Shift(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, h):
        return h + self.offset


class ToyModel(nn.Module):
    """Duplicating the second block adds gamma. Drift depends on the input."""

    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList([nn.Identity(), Shift()])

    def forward(self, input_ids, **kwargs):
        h = input_ids.float().unsqueeze(-1)
        for block in self.transformer.h:
            h = block(h)
        return SimpleNamespace(loss=torch.nn.functional.softplus(-h).mean(),
                               logits=torch.cat([h, torch.zeros_like(h)], dim=-1))


class TestConfirmationDrift(unittest.TestCase):
    def setUp(self):
        self.model = ToyModel().eval()
        self.sel = torch.tensor([4, 8, 5]).reshape(-1, 1, 1)
        self.conf = torch.tensor([1, 2, 3]).reshape(-1, 1, 1)
        self.args = SimpleNamespace(device="cpu", gamma_grid=[0., 0.5],
                                    n_boot_sel=100, n_boot_conf=100,
                                    kl_batches=3, kl_batches_conf=3,
                                    drift_batches=2, eps_kl=0.05, eps_rep=0.05)

    def evaluate(self):
        base_sel = comparison.batch_losses(self.model, self.sel, "cpu")
        base_conf = comparison.batch_losses(self.model, self.conf, "cpu")
        with contextlib.redirect_stdout(io.StringIO()):
            result = comparison.evaluate_method(
                self.model, 0, "copy_next", None, self.sel, self.conf,
                base_sel, base_conf, self.args, comparison.OTConfig())
        np.testing.assert_array_equal(
            comparison.batch_losses(self.model, self.conf, "cpu"), base_conf)
        return result

    def tearDown(self):
        self.assertFalse(self.model.transformer.h[1]._forward_pre_hooks)

    def test_positive_gate_uses_confirmation_inputs(self):
        row = self.evaluate()
        self.assertEqual(row["selected_gamma"], 0.5)
        self.assertAlmostEqual(row["selection_rep"], 0.25 * (1/16 + 1/64) / 2)
        self.assertAlmostEqual(row["confirmation_rep"], 0.25 * (1 + 1/4) / 2)
        self.assertEqual(row["confirmation_rep_source"], "confirmation")
        h = self.conf.float().flatten() + 1
        nll = torch.nn.functional.softplus
        expected = nll(-h - 0.5).double() - nll(-h).double()
        np.testing.assert_allclose(row["paired_confirmation"], expected.numpy(),
                                   atol=1e-7, rtol=0)
        self.assertLess(row["confirmation_ci"][1], 0)
        self.assertLess(row["confirmation_KL"], self.args.eps_kl)
        self.assertFalse(row["confirmed"])  # fails only the new drift measurement

    def test_identity_has_zero_drift(self):
        self.args.eps_rep = 0
        row = self.evaluate()
        self.assertEqual(row["selected_gamma"], 0)
        self.assertEqual(row["confirmation_rep"], 0)
        self.assertEqual(row["confirmation_rep_source"], "identity")
        self.assertEqual(row["paired_confirmation"], [0.] * len(self.conf))

    def test_failed_probe_releases_hook(self):
        measure = comparison.measure_drift1

        def fail_on_confirmation(model, ins, pool, device, n_batches):
            if pool is self.conf:
                ins.measure_drift = True
                ins.set_gamma(0.0)
                raise RuntimeError("probe failed")
            return measure(model, ins, pool, device, n_batches)

        with patch.object(comparison, "measure_drift1", fail_on_confirmation):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                self.evaluate()

    def test_original_files_document_reused_selection_drift(self):
        data = ROOT / "results"
        comparison_file = (data / "gpt2_baseline_comparison" /
                           "gpt2_fixed_position_baseline_comparison.json")
        standalone_file = (data / "gpt2_confirmation_f12_f13_g03" /
                           "confirmation_gpt2-large_i11_g0p3.json")
        rows = json.loads(comparison_file.read_text())["results"]
        single = json.loads(standalone_file.read_text())
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r["selection_rep"] == r["confirmation_rep"] for r in rows))
        row = next(r for r in rows if r["method"] == "barycenter")
        self.assertEqual(row["selected_gamma"], single["gamma"])
        self.assertEqual(row["position"], single["position"])
        self.assertEqual(row["paired_confirmation"], single["paired_differences"])
        self.assertEqual(row["confirmation_KL"], single["output_KL"])
        self.assertAlmostEqual(row["confirmation_rep"], 0.0019305413, places=10)
        self.assertAlmostEqual(single["representation_drift"], 0.0019823511, places=10)
        print("Original comparison: all 10 drift entries reuse selection values.")
        print("Entropic gamma 0.3: comparison %.10f, standalone %.10f."
              % (row["confirmation_rep"], single["representation_drift"]))


if __name__ == "__main__":
    unittest.main()
