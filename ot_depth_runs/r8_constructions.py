"""
r8_constructions.py -- candidate blocks for R8 (Llama-3.2-1B), see review/r8/PLAN.md.

Arms (PLAN.md, Section 4). Every arm is training-free and is inserted through the
same gate G_{m,gamma}(h) = h + gamma * (G_m(h) - h) (otdepth.GatedBlock).

  otdus_released  line-by-line port of average_weight_ot() from the code released
                  with Cao, Wang & Aletras, "Optimal transport depth up-scaling"
                  (github.com/voalmciaf/OpT-DeUS, commit 930c5d84ef55,
                  Model/OT-DUS.py, Apache-2.0; licence in third_party/OpT-DeUS/),
                  WITHOUT the final zero-initialisation of o_proj and down_proj.
  otdus_aligned   the same algorithm with every transport plan T replaced by its
                  barycentric projection B = T diag(1 / colsum T) (the OTFusion
                  normalisation T diag(1/beta), Singh & Jaggi 2020, with beta the
                  plan's realised column marginal; identical when Sinkhorn has
                  converged). Not in the released code: our variant.
  otdus_zero      otdus_released followed by the released zero-initialisation of
                  o_proj and down_proj. Check only (V2): the block is the identity.
  barycenter      the paper's construction: otdepth.free_support_barycenter on the
                  coupled SwiGLU unit descriptors [gate_r, up_r, down_{:,r}],
                  gauge-fixed exactly as otbli.atomize.mlp_atoms(gauge_fix=True)
                  (||up_r|| = 1, the scale folded into down_r); all other tensors
                  linearly interpolated at tau = 1/2.
  naive, copy_next  otdepth.build_candidate, unchanged.

Changes with respect to the released OT-DUS code (notice under Apache-2.0, 4(b)):
  * the fusion takes the two neighbouring layers' state dicts instead of a model
    and two indices;
  * the uniform marginals are created on the device and in the dtype of the cost
    matrix (the released script runs on CPU in float32 because its model never
    leaves the CPU; pass otdus_device="cpu" to reproduce that exactly);
  * ot.sinkhorn is called with log=True to record diagnostics, which does not
    change the returned plan;
  * the 'aligned' variant, the zero-init switch and all diagnostics are additions.
"""

import copy
import hashlib
import math
import warnings

import numpy as np
import torch

import otdepth as od

ARMS = ("otdus_released", "otdus_aligned", "barycenter", "naive", "copy_next")
CHECK_ARMS = ("otdus_zero",)
ALL_ARMS = ARMS + CHECK_ARMS

# Released OT-DUS constants (Model/OT-DUS.py @ 930c5d8)
OTDUS_REG = 0.06
OTDUS_NUM_ITER_MAX = 10000

# keys of a transformers LlamaDecoderLayer state dict (no biases in Llama-3.2)
LLAMA_LAYER_KEYS = (
    "self_attn.q_proj.weight", "self_attn.k_proj.weight",
    "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    "input_layernorm.weight", "post_attention_layernorm.weight",
)


# ---------------------------------------------------------------------------
# OT-DUS: plans
# ---------------------------------------------------------------------------

def _plan_diagnostics(T, M, reg, log, caught):
    n1, n2 = T.shape
    rs = T.sum(1)
    cs = T.sum(0)
    with torch.no_grad():
        k_zero = float((torch.exp(M / (-reg)) == 0).float().mean().item())
        B = T / cs.clamp_min(1e-38)[None, :]
        ipr = 1.0 / (B * B).sum(0).clamp_min(1e-38)      # effective sources per target
        d = {
            "shape": [int(n1), int(n2)],
            "niter": int(log.get("niter", -1)),
            "err_last": (float(log["err"][-1]) if log.get("err") else None),
            "warnings": [str(w.message) for w in caught],
            "numerical_error_break": any("numerical errors" in str(w.message)
                                         for w in caught),
            "not_converged": any("did not converge" in str(w.message)
                                 for w in caught),
            "mass": float(T.sum().item()),
            "row_marginal_maxdev": float((rs * n1 - 1).abs().max().item()),
            "col_marginal_maxdev": float((cs * n2 - 1).abs().max().item()),
            "zero_cols": int((cs <= 0).sum().item()),
            "cost_min": float(M.min().item()),
            "cost_median": float(M.flatten().median().item()),
            "cost_max": float(M.max().item()),
            "kernel_underflow_frac": k_zero,
            "eff_sources_median": float(ipr.median().item()),
            "eff_sources_max": float(ipr.max().item()),
        }
        if n1 == n2:
            d["argmax_is_identity_frac"] = float(
                (T.argmax(0) == torch.arange(n2, device=T.device)).float()
                .mean().item())
    return d


def compute_ot_mapping(W1, W2, reg=OTDUS_REG, numItermax=OTDUS_NUM_ITER_MAX):
    """compute_ot_mapping() of the released code (cost torch.cdist p=2, uniform
    marginals, ot.sinkhorn with reg 0.06 and numItermax 10000), returning the
    plan and diagnostics. The released function passes numItermax=10000
    literally; the default here is the same value."""
    import ot
    M = torch.cdist(W1, W2, p=2)
    a = torch.ones(W1.shape[0], dtype=M.dtype, device=M.device) / W1.shape[0]
    b = torch.ones(W2.shape[0], dtype=M.dtype, device=M.device) / W2.shape[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        T, log = ot.sinkhorn(a, b, M, reg, numItermax=numItermax, log=True)
    diag = _plan_diagnostics(T, M, reg, log, caught)
    del M
    return T, diag


def barycentric_projection(T):
    """B = T diag(1/colsum T): every column is a probability vector, so B^T W
    averages source rows instead of scaling them by ~1/n. A column with zero
    or non-finite mass (kernel underflow) falls back to the identity column
    (square plans only); the number of such columns is returned."""
    cs = T.sum(0)
    bad = ~(torch.isfinite(cs) & (cs > 0))
    B = T / torch.where(bad, torch.ones_like(cs), cs)[None, :]
    n_bad = int(bad.sum().item())
    if n_bad:
        if T.shape[0] != T.shape[1]:
            raise RuntimeError("zero-mass column in a non-square plan")
        idx = torch.nonzero(bad).flatten()
        B[:, idx] = 0.0
        B[idx, idx] = 1.0
    return B, n_bad


def _cos(a, b):
    a = a.flatten().double()
    b = b.flatten().double()
    den = a.norm() * b.norm()
    return float((a @ b / den).item()) if den > 0 else float("nan")


def _ratio(a, b):
    nb = b.double().norm()
    return float((a.double().norm() / nb).item()) if nb > 0 else float("nan")


# ---------------------------------------------------------------------------
# OT-DUS: fusion (port of average_weight_ot)
# ---------------------------------------------------------------------------

def otdus_fuse(prev_sd, next_sd, variant="released", plan_cache=None,
               plan_diag=None, fused_diag=None, device=None,
               reg=OTDUS_REG, num_iter_max=OTDUS_NUM_ITER_MAX):
    """Port of average_weight_ot(previous_index, next_index, model).

    prev_sd / next_sd: state dicts of the two neighbouring decoder layers.
    variant 'released': apply_mapping(W, T) = T.T @ W and T_in = T, as released.
    variant 'aligned' : T replaced by barycentric_projection(T) wherever it is
                        applied (aligned rows and input maps).
    plan_cache: dict shared between variants at one position. The plans of
      q/k/v/o/down depend only on the two layers and are shared; the plans of
      gate/up depend on the variant through their input map and are not.
    Returns a dict key -> fused float32 tensor on `device`.
    """
    if variant not in ("released", "aligned"):
        raise ValueError(variant)
    if plan_cache is None:
        plan_cache = {}
    if device is None:
        device = next(iter(prev_sd.values())).device
    n_fallback = {}

    def get_plan(key, W1, W2, shared):
        ck = f"{key}|{'shared' if shared else variant}"
        if ck not in plan_cache:
            T, d = compute_ot_mapping(W1, W2, reg, num_iter_max)
            plan_cache[ck] = T
            if plan_diag is not None:
                plan_diag[ck] = d
        return plan_cache[ck]

    def used(T, tag):
        if variant == "released":
            return T
        B, nb = barycentric_projection(T)
        n_fallback[tag] = nb
        return B

    T_cache = {}
    fused_weight = {}
    aligned = {}
    for key in prev_sd:                       # same iteration order as released
        W1 = prev_sd[key].detach().to(device=device, dtype=torch.float32)
        W2 = next_sd[key].detach().to(device=device, dtype=torch.float32)
        if key in ["input_layernorm.weight"]:               # T_in = identity
            fused_weight[key] = (W1 + W2) / 2
        if key in ["self_attn.q_proj.weight", "self_attn.k_proj.weight",
                   "self_attn.v_proj.weight"]:              # T_in = identity
            T_out = get_plan(key, W1, W2, shared=True)
            T_cache[key] = T_out
            W1_aligned = used(T_out, key).T @ W1             # apply_mapping
            aligned[key] = (W1, W1_aligned)
            fused_weight[key] = (W1_aligned + W2) / 2
        if key in ["self_attn.o_proj.weight", "mlp.down_proj.weight"]:
            T_out = get_plan(key, W1, W2, shared=True)      # T_in = identity
            T_cache[key] = T_out
            W1_aligned = used(T_out, key).T @ W1
            aligned[key] = (W1, W1_aligned)
            fused_weight[key] = (W1_aligned + W2) / 2
        if key == "post_attention_layernorm.weight":
            T_in = used(T_cache["self_attn.o_proj.weight"], key + "<-o_proj")
            I = torch.zeros_like(T_in)
            I.fill_diagonal_(1.0)
            T_in = 0.5 * T_in + 0.5 * I    # averaged over both residual paths
            T_cache[key] = T_in
            W1_aligned = W1 @ T_in
            aligned[key] = (W1, W1_aligned)
            fused_weight[key] = (W1_aligned + W2) / 2
        if key in ["mlp.gate_proj.weight", "mlp.up_proj.weight"]:
            T_in = used(T_cache["self_attn.o_proj.weight"], key + "<-o_proj")
            W1_in = W1 @ T_in                                # T_in = T_{o_proj}
            T_out = get_plan(key, W1_in, W2, shared=False)
            T_cache[key] = T_out
            W1_aligned = used(T_out, key).T @ W1_in
            aligned[key] = (W1, W1_aligned)
            fused_weight[key] = (W1_aligned + W2) / 2

    missing = set(prev_sd) - set(fused_weight)
    if missing:
        raise RuntimeError(f"OT-DUS port: unhandled keys {sorted(missing)}; "
                           "the released code would fail to load this layer")
    if fused_diag is not None:
        for key, Wf in fused_weight.items():
            W2 = next_sd[key].detach().to(device=device, dtype=torch.float32)
            W1 = prev_sd[key].detach().to(device=device, dtype=torch.float32)
            d = {"fused_over_next_norm": _ratio(Wf, W2),
                 "cos_fused_next": _cos(Wf, W2),
                 "cos_prev_next": _cos(W1, W2)}
            if key in aligned:
                W1o, W1a = aligned[key]
                d["aligned_over_prev_norm"] = _ratio(W1a, W1o)
                d["cos_aligned_next"] = _cos(W1a, W2)
            fused_diag[key] = d
        fused_diag["_identity_fallback_columns"] = n_fallback
    return fused_weight


def build_otdus(model, i, variant, plan_cache=None, plan_diag=None,
                fused_diag=None, device=None, zero_init=False):
    """Candidate for insertion after block i from blocks i and i+1."""
    blocks = od.get_blocks(model)
    prev_sd = blocks[i].state_dict()
    next_sd = blocks[i + 1].state_dict()
    if device is None:
        device = next(model.parameters()).device
    fused = otdus_fuse(prev_sd, next_sd, variant, plan_cache, plan_diag,
                       fused_diag, device)
    cand = copy.deepcopy(blocks[i])
    p = next(cand.parameters())
    cand.load_state_dict({k: v.to(p.device, p.dtype) for k, v in fused.items()},
                         strict=True)
    if zero_init:                                   # released lines after fusion
        with torch.no_grad():
            torch.nn.init.zeros_(cand.self_attn.o_proj.weight)
            torch.nn.init.zeros_(cand.mlp.down_proj.weight)
    return cand


# ---------------------------------------------------------------------------
# Barycenter with the SwiGLU gauge fix
# ---------------------------------------------------------------------------

@torch.no_grad()
def gauge_fixed_descriptors(block):
    """Same coordinates as otbli.atomize.mlp_atoms(layer, gauge_fix=True):
    [G | U / s | D^T * s] with s = ||U_r||. silu(G x) * (U x) is linear in U_r,
    so dividing U_r by s and multiplying column r of D by s leaves the MLP
    function unchanged; the descriptors are a valid parameterisation."""
    G = block.mlp.gate_proj.weight.float()
    U = block.mlp.up_proj.weight.float()
    Dt = block.mlp.down_proj.weight.float().t()
    s = U.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.cat([G, U / s, Dt * s], dim=1).contiguous().detach()


def build_barycenter_gf(model, i, tau=0.5, bary_kwargs=None, verbose=False):
    import time
    if od.arch_of(model) != "llama":
        raise ValueError("gauge-fixed barycenter is defined for gated (llama) MLPs")
    blocks = od.get_blocks(model)
    blk_i, blk_j = blocks[i], blocks[i + 1]
    cand = copy.deepcopy(blk_i)
    od._interp_all(cand, blk_i, blk_j, tau)        # attention, norms (and MLP)
    X1 = gauge_fixed_descriptors(blk_i)
    X2 = gauge_fixed_descriptors(blk_j)
    bk = dict(od.BARY_DEFAULTS)
    bk.update(bary_kwargs or {})
    bk.pop("tau", None)
    t0 = time.time()
    Z = od.free_support_barycenter(X1, X2, tau=tau, **bk)
    if verbose:
        print(f"    barycenter(gauge-fixed) i={i}: {time.time()-t0:.1f}s")
    od.write_descriptors(cand, "llama", Z)         # MLP overwritten with Z
    return cand


# ---------------------------------------------------------------------------
# Builder, hashing, checks
# ---------------------------------------------------------------------------

class R8Builder:
    """Builds every arm at a position, sharing OT-DUS plans between arms at the
    same position and collecting OT-DUS diagnostics (V5)."""

    def __init__(self, model, tau=0.5, bary_kwargs=None, otdus_device=None,
                 verbose=False):
        self.model = model
        self.tau = tau
        self.bary_kwargs = bary_kwargs or {}
        self.otdus_device = otdus_device
        self.verbose = verbose
        self._pos = None
        self._plans = {}
        self.diag = {}          # str(i) -> {"plans": {...}, "<variant>": {...}}

    def reset(self):
        self._pos = None
        self._plans = {}

    def build(self, i, arm):
        if i != self._pos:
            self._plans = {}
            self._pos = i
        if arm in ("naive", "copy_next"):
            cand = od.build_candidate(self.model, i, arm, tau=self.tau)
        elif arm == "barycenter":
            cand = build_barycenter_gf(self.model, i, self.tau,
                                       self.bary_kwargs, self.verbose)
        elif arm in ("otdus_released", "otdus_aligned", "otdus_zero"):
            variant = "aligned" if arm == "otdus_aligned" else "released"
            di = self.diag.setdefault(str(i), {})
            pdiag = di.setdefault("plans", {})
            fdiag = {}
            cand = build_otdus(self.model, i, variant, self._plans, pdiag,
                               fdiag, self.otdus_device,
                               zero_init=(arm == "otdus_zero"))
            if arm != "otdus_zero":
                di[variant] = fdiag
        else:
            raise ValueError(f"unknown arm {arm}")
        for n, p in cand.named_parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError(f"{arm} at i={i}: non-finite values in {n}")
        cand.eval()
        for p in cand.parameters():
            p.requires_grad_(False)
        return cand


def state_hash(module):
    """sha256 over (name, shape, dtype, raw bytes) of the state dict."""
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def check_identity_insertion(model, batch, i, cand, device, gamma=1.0):
    """V2: inserting `cand` at gamma leaves the logits bit-identical."""
    x = batch.to(device)
    base = model(x).logits
    with od.inserted(model, i, cand, gamma):
        ins = model(x).logits
    return bool(torch.equal(base, ins)), float((base - ins).abs().max().item())


@torch.no_grad()
def gauge_fix_function_check(block, n_tokens=256, seed=0, scale=1.0):
    """V4: writing a block's own gauge-fixed descriptors back into a copy does
    not change the MLP function (float32 rounding only), and ||up_r|| = 1."""
    p = next(block.parameters())
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(n_tokens, block.mlp.gate_proj.weight.shape[1],
                     generator=g) * scale).to(p.device, p.dtype)
    ref = block.mlp(x)
    other = copy.deepcopy(block)
    X = gauge_fixed_descriptors(block)
    od.write_descriptors(other, "llama", X)
    out = other.mlp(x)
    rel = float(((out - ref).norm() / ref.norm().clamp_min(1e-30)).item())
    up_norm_dev = float((other.mlp.up_proj.weight.float().norm(dim=1) - 1)
                        .abs().max().item())
    return rel, up_norm_dev
