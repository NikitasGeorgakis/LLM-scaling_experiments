"""Numerical unit tests for OT-DUS initialization, using synthetic layers only.

Run python3 -B -m unittest -v test_otdus_paper.py from this directory.
"""

import json
import unittest

import numpy as np
from scipy.special import expit

if __package__:
    from . import otdus_paper as ot
else:
    import otdus_paper as ot


Q, K, V, O = (f"self_attn.{s}_proj.weight" for s in ("q", "k", "v", "o"))
GATE, UP, DOWN = (f"mlp.{s}_proj.weight" for s in ("gate", "up", "down"))
ATTN_NORM = "input_layernorm.weight"
MLP_NORM = "post_attention_layernorm.weight"
SHAPES = {Q: (4, 4), K: (2, 4), V: (2, 4), O: (4, 4),
          GATE: (5, 4), UP: (5, 4), DOWN: (4, 5),
          ATTN_NORM: (4,), MLP_NORM: (4,)}


def tiny_layers(count, seed=74):
    rng = np.random.default_rng(seed)
    return [{key: rng.normal(1 if len(shape) == 1 else 0, 0.08, shape)
             for key, shape in SHAPES.items()} for _ in range(count)]


def direct_plan(x, y):
    """Independent multiplicative iteration for well-conditioned tiny costs."""
    cost = np.linalg.norm(x[:, None] - y[None, :], axis=-1)
    kernel = np.exp(-cost / 0.06)
    n, m = kernel.shape
    v = np.ones(m)
    for _ in range(2000):
        u = 1 / (n * (kernel @ v))
        v = 1 / (m * (kernel.T @ u))
        p = u[:, None] * kernel * v[None, :]
        if np.max(np.abs(n * p.sum(axis=1) - 1)) < 1e-13:
            return p
    raise AssertionError("Reference computation did not converge")


def direct_fusion(a, b):
    """Independent reference using explicit maps and unmodified row costs."""
    p = {k: direct_plan(a[k], b[k]) for k in (Q, K, V, O, GATE, UP, DOWN)}
    result = {k: (p[k].T @ a[k] + b[k]) / 2 for k in (Q, K, V)}
    for key in (GATE, UP):
        result[key] = ((p[key].T @ a[key]) @ p[O] + b[key]) / 2
    result[ATTN_NORM] = (a[ATTN_NORM] + b[ATTN_NORM]) / 2
    residual = (np.eye(4) + p[O]) / 2
    result[MLP_NORM] = (residual.T @ a[MLP_NORM] + b[MLP_NORM]) / 2
    result[O] = np.zeros_like(a[O])
    result[DOWN] = np.zeros_like(a[DOWN])
    return result


def single_token(layers, hidden):
    """One-token GQA has attention probability one in each head."""
    def rms(x):
        return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)

    x = hidden
    for layer in layers:
        vals = (rms(x) * layer[ATTN_NORM]) @ layer[V].T
        x = x + np.repeat(vals, 2, axis=-1) @ layer[O].T
        z = rms(x) * layer[MLP_NORM]
        g = z @ layer[GATE].T
        x = x + ((g * expit(g)) * (z @ layer[UP].T)) @ layer[DOWN].T
    return x


class TransportTests(unittest.TestCase):
    def test_euclidean_cost_and_raw_mass(self):
        # Two points at distance 2 * reg give a closed form. Squaring the
        # cost, dividing by its mean or normalizing columns all change it.
        x = np.array([[0.0], [0.12]])
        t = np.exp(-2)
        expected = np.array([[1, t], [t, 1]]) / (2 * (1 + t))
        np.testing.assert_allclose(ot.transport_plan(x, x), expected, atol=1e-14, rtol=0)

    def test_rectangular_uniform_marginals(self):
        rng = np.random.default_rng(2026)
        a, b = rng.normal(0, 0.1, (7, 3)), rng.normal(0, 0.1, (4, 3))
        plan = ot.transport_plan(a, b)
        np.testing.assert_allclose(plan.sum(axis=1), 1/7, rtol=1e-9, atol=0)
        np.testing.assert_allclose(plan.sum(axis=0), 1/4, rtol=1e-9, atol=0)
        np.testing.assert_allclose(plan, direct_plan(a, b), rtol=1e-8, atol=1e-13)

    def test_log_solver_survives_an_underflowed_kernel(self):
        a = np.zeros((3, 2))
        b = np.array([[200., 500.], [400., 900.]])
        # With identical source rows the unique entropic plan is uniform.
        with np.errstate(under="ignore"):
            self.assertTrue(np.all(np.exp(-np.linalg.norm(b, axis=1)/0.06) == 0))
        np.testing.assert_allclose(ot.transport_plan(a, b), 1/6, rtol=1e-12)

    def test_invalid_inputs_and_iteration_exhaustion(self):
        a = np.array([[0.0], [0.1]])
        b = np.array([[0.0], [0.3]])
        for options in (dict(reg=0), dict(reg=np.nan), dict(tol=-1),
                        dict(tol=1), dict(max_iter=0), dict(max_iter=2.5)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ot.transport_plan(a, b, **options)
        with self.assertRaisesRegex(RuntimeError, "relative row error"):
            ot.transport_plan(a, b, max_iter=1)


class InitializationTests(unittest.TestCase):
    def test_raw_gate_and_up_costs_before_mapping(self):
        a, b = tiny_layers(2)
        out = ot.fuse_pair(dict(reversed(list(a.items()))), b)
        t_o = direct_plan(a[O], b[O])
        self.assertGreater(np.linalg.norm(t_o - t_o.T), 1e-3)
        for key in (GATE, UP):
            with self.subTest(projection=key):
                mapped = a[key] @ t_o
                raw = direct_plan(a[key], b[key])
                late = direct_plan(mapped, b[key])
                expected = (raw.T @ mapped + b[key]) / 2
                wrong_order = (late.T @ mapped + b[key]) / 2
                self.assertGreater(np.max(np.abs(expected - wrong_order)), 1e-5)
                np.testing.assert_allclose(out[key], expected, atol=1e-11, rtol=0)

    def test_all_eight_insertions_and_original_weights(self):
        layers = tiny_layers(16)
        saved = [{k: v.copy() for k, v in layer.items()} for layer in layers]
        diagnostics = {}
        expanded = ot.expand_layers(layers, diagnostics=diagnostics)
        self.assertEqual(len(expanded), 24)
        self.assertEqual(tuple(diagnostics), tuple(range(7, 15)))
        json.dumps(diagnostics, allow_nan=False)
        for i, original in enumerate(layers):
            new_index = i + max(0, i - 7)
            self.assertIs(expanded[new_index], original)
            for key in SHAPES:
                np.testing.assert_array_equal(original[key], saved[i][key])
        # The inserted blocks follow original one-based layers 8 through 15.
        for j, i in enumerate(range(7, 15)):
            with self.subTest(after_layer=i+1):
                actual = expanded[8 + 2*j]
                reference = direct_fusion(saved[i], saved[i+1])
                self.assertEqual(set(actual), set(SHAPES))
                for key, value in actual.items():
                    self.assertEqual(value.dtype, np.float64)
                    np.testing.assert_allclose(value, reference[key], atol=5e-11, rtol=0)
                for key in (O, DOWN):
                    self.assertEqual(np.count_nonzero(actual[key]), 0)
                self.assertEqual(set(diagnostics[i]), {Q, K, V, O, GATE, UP, DOWN})
                for key, info in diagnostics[i].items():
                    self.assertEqual(info["shape"], [SHAPES[key][0]] * 2)
                    self.assertAlmostEqual(info["mass"], 1., places=12)
                    self.assertLessEqual(info["row_marginal_maxdev"], 1e-9)
                    self.assertLessEqual(info["col_marginal_maxdev"], 1e-9)
        x = np.random.default_rng(25).normal(size=(11, 4))
        np.testing.assert_array_equal(single_token(layers, x), single_token(expanded, x))

    def test_bad_architecture(self):
        for depth in (0, 1, 3, 15, 16.5):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                ot.insertion_positions(depth)
        a, b = tiny_layers(2)
        for bad in (dict(b, bias=np.ones(4)), {**b, V: np.zeros((3, 4))},
                    {**b, GATE: np.zeros((5, 2))}, {**b, UP: b[UP] * np.nan}):
            with self.assertRaises(ValueError):
                ot.fuse_pair(a, bad)


if __name__ == "__main__":
    unittest.main()
