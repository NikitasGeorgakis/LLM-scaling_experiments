"""OT-DUS initialization for bias-free Llama blocks, in NumPy and SciPy.

Cao, Wang and Aletras (2026), Optimal Transport Depth Up-Scaling,
Table 1 and Algorithm 1, pp. 10901–10902, and Appendix A, p. 10912.
https://aclanthology.org/2026.findings-emnlp.520.pdf

Line 4 uses unmodified weight rows. In particular, the gate and up costs
precede the input mapping in line 6. All seven plans are joint probability
matrices. Neither costs nor plans are rescaled. The regularization is from
Appendix A. Float64 log-domain iteration, the residual test and its cap are
numerical choices. The vector convention for RMSNorm is given in fuse_pair.
Only the initialization is implemented here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np
from scipy.spatial.distance import cdist

REG = 0.06
TOL = 1e-9
MAX_ITER = 10_000

_Q, _K, _V, _O = (f"self_attn.{s}_proj.weight" for s in ("q", "k", "v", "o"))
_GATE, _UP, _DOWN = (f"mlp.{s}_proj.weight" for s in ("gate", "up", "down"))
_PRE_ATTN = "input_layernorm.weight"
_PRE_MLP = "post_attention_layernorm.weight"
_PROJECTIONS = (_Q, _K, _V, _O, _GATE, _UP, _DOWN)
LLAMA_LAYER_KEYS = _PROJECTIONS + (_PRE_ATTN, _PRE_MLP)


def _array(value, name, ndim):
    a = np.asarray(value)
    if a.ndim != ndim or not a.size or a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a nonempty real {ndim}-D array")
    if not np.isfinite(a).all():
        raise ValueError(f"Non-finite entries in {name}")
    return a


def _validate_layer(layer):
    if not isinstance(layer, Mapping) or set(layer) != set(LLAMA_LAYER_KEYS):
        raise ValueError(f"Expected exactly the nine bias-free Llama weights {LLAMA_LAYER_KEYS}")
    a = {k: _array(layer[k], k, 2 if k in _PROJECTIONS else 1)
         for k in LLAMA_LAYER_KEYS}
    hidden = a[_PRE_ATTN].size
    q, kv, width = (a[k].shape[0] for k in (_Q, _K, _GATE))
    shapes = ((q, hidden), (kv, hidden), (kv, hidden), (hidden, q),
              (width, hidden), (width, hidden), (hidden, width),
              (hidden,), (hidden,))
    for k, shape in zip(LLAMA_LAYER_KEYS, shapes):
        if a[k].shape != shape:
            raise ValueError(f"{k} has shape {a[k].shape}, expected {shape}")
    return a


def _tiles(matrix):
    # A single dense 8192 by 8192 float64 plan occupies 512 MiB. Limit the
    # additional exponential workspace to about 8 MiB, including on transpose.
    step = max(1, (1 << 20) // matrix.shape[1])
    for start in range(0, matrix.shape[0], step):
        yield matrix[start:start + step]


def _log_normalize_rows(log_p):
    """In-place row normalization by shifted log-sum-exp."""
    log_n = np.log(log_p.shape[0])
    for tile in _tiles(log_p):
        tile -= tile.max(axis=1, keepdims=True)
        tile -= np.log(np.exp(tile).sum(axis=1, keepdims=True)) + log_n


def transport_plan(x, y, *, reg=REG, tol=TOL, max_iter=MAX_ITER, diagnostics=None):
    """Compute a raw Sinkhorn coupling for two matrices of row vectors.

    The ground cost is Euclidean distance. For an n by m coupling P, the
    accepted relative errors are max|n P 1 - 1| and max|m P.T 1 - 1|,
    each at most tol. Exhausting the iteration budget raises RuntimeError.
    Optional diagnostics must be a mutable dictionary.
    """
    x, y = _array(x, "x", 2), _array(y, "y", 2)
    if x.shape[1] != y.shape[1]:
        raise ValueError("Rows must have the same number of features")
    for name, v in (("reg", reg), ("tol", tol)):
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if tol >= 1:
        raise ValueError("tol must be less than 1")
    if isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")

    # Euclidean distances on the original rows, without squaring or dividing
    # by a mean. Reuse the dense cost buffer as the log plan, then as P.
    log_p = cdist(x, y, metric="euclidean")
    n, m = log_p.shape
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        log_p /= -float(reg)
        if not np.isfinite(log_p).all():
            raise FloatingPointError("Non-finite scaled transport costs")
        for iteration in range(1, max_iter + 1):
            _log_normalize_rows(log_p)
            _log_normalize_rows(log_p.T)
            if iteration == 1 or iteration % 10 == 0 or iteration == max_iter:
                # The last half-step fixes columns. Test rows first without
                # materializing a second plan. Verify both marginals on return.
                row_err = max(float(np.abs(n * np.exp(t).sum(axis=1) - 1).max())
                              for t in _tiles(log_p))
                if row_err <= tol:
                    break
        else:
            raise RuntimeError(f"Sinkhorn failed after {max_iter} iterations "
                               f"(relative row error {row_err:.3e}, tolerance {tol:g})")
        plan = np.exp(log_p, out=log_p)
    row_err = float(np.abs(n * plan.sum(axis=1) - 1).max())
    col_err = float(np.abs(m * plan.sum(axis=0) - 1).max())
    if not (row_err <= tol and col_err <= tol):
        raise RuntimeError(f"Sinkhorn marginal errors {row_err:.3e}, {col_err:.3e} "
                           f"exceed tolerance {tol:g}")
    if diagnostics is not None:
        diagnostics.update(shape=[n, m], mass=float(plan.sum()), niter=iteration,
                           row_marginal_maxdev=row_err, col_marginal_maxdev=col_err)
    return plan


def fuse_pair(prev, nxt, *, reg=REG, tol=TOL, max_iter=MAX_ITER, diagnostics=None):
    """Return one initialized state dict from two original adjacent blocks.

    Inputs use local LLAMA_LAYER_KEYS and [out, in] projection matrices.
    The result owns float64 arrays. Inputs are unchanged. If supplied,
    diagnostics receives a record for each of the seven projections.

    Table 1 assigns the same channel map to both sides of each normalization
    and excludes normalization from the OT solve. Algorithm 1's two-sided
    matrix rule is ambiguous for a 1-D RMSNorm scale. As in the released
    implementation, apply the shared map once to that vector as a row.
    """
    a, b = _validate_layer(prev), _validate_layer(nxt)
    for key in LLAMA_LAYER_KEYS:
        if a[key].shape != b[key].shape:
            raise ValueError(f"Neighboring layers differ in shape at {key}")

    result, records = {}, {}
    output_plan = None
    for key in _PROJECTIONS:
        left = np.asarray(a[key], dtype=np.float64)
        right = np.asarray(b[key], dtype=np.float64)
        # Solve line 7 from the line 4 costs before replacing left in line 6.
        # This order differs from computing gate/up costs on mapped inputs.
        records[key] = {}
        try:
            plan = transport_plan(left, right, reg=reg, tol=tol, max_iter=max_iter,
                                  diagnostics=records[key])
        except (RuntimeError, FloatingPointError) as exc:
            raise type(exc)(f"{key}: {exc}") from exc
        if key == _O:
            output_plan = plan
        if key in (_GATE, _UP):
            left = left @ output_plan
        # The input map for Q, K, V, O and down is the identity.
        fused = plan.T @ left
        fused += right
        fused *= 0.5
        result[key] = fused
        del plan, left, right

    for key in (_PRE_ATTN, _PRE_MLP):
        scale = np.asarray(a[key], dtype=np.float64)
        if key == _PRE_MLP:
            scale = (scale + scale @ output_plan) * 0.5
        result[key] = (scale + np.asarray(b[key], dtype=np.float64)) * 0.5

    for key, value in result.items():
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Non-finite fused weight {key}")
    # Line 11 follows fusion. In particular the O plan was needed above.
    result[_O].fill(0)
    result[_DOWN].fill(0)
    if diagnostics is not None:
        diagnostics.update(records)
    return result


def insertion_positions(depth: int) -> range:
    """Zero-based indices of the original left neighbors in Algorithm 1."""
    if isinstance(depth, bool) or not isinstance(depth, Integral) or depth < 2 or depth % 2:
        raise ValueError("Expected a positive even base depth")
    return range(depth // 2 - 1, depth - 1)


def expand_layers(layers: Sequence[Mapping], *, reg=REG, tol=TOL,
                  max_iter=MAX_ITER, diagnostics=None) -> list[Mapping]:
    """Interleave new blocks after original one-based layers n/2 through n-1.

    A sixteen-block input gives twenty-four blocks. The result references
    the original blocks unchanged. Diagnostics are keyed by the zero-based
    left index in the original model. Use fuse_pair to stream large models.
    """
    positions = insertion_positions(len(layers))
    expanded, records = [], {}
    for i, layer in enumerate(layers):
        expanded.append(layer)
        if i in positions:
            records[i] = {}
            expanded.append(fuse_pair(layer, layers[i + 1], reg=reg, tol=tol,
                                      max_iter=max_iter, diagnostics=records[i]))
    if diagnostics is not None:
        diagnostics.update(records)
    return expanded
