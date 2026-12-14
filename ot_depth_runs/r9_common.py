"""Helpers shared by the R9 scripts (review/r9/PLAN.md).

Nothing here changes how a candidate is built, evaluated or selected: the
evaluation loop below is otdepth.eval_candidate without the C_eff timing
passes (C_eff does not depend on how the block's weights were obtained), and
test_r9.py checks that its records are identical to eval_candidate's.
"""
import hashlib
import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch

import otdepth as od


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def env_info(device):
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "host": platform.node()}
    for mod in ("transformers", "scipy", "ot", "datasets", "tokenizers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    info["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
    return info


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return None


def file_sha(path):
    return od.sha256_file(path) if path and os.path.exists(path) else None


def state_hash(module):
    """sha256 over (name, shape, dtype, raw bytes) of a state dict; the same
    definition as r8_constructions.state_hash."""
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    return str(o)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=jsonable)
    os.replace(tmp, path)


def boot_means(d, n_boot, seed):
    """Bootstrap distribution of the mean of d over its first axis (batches)."""
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.shape[0], size=(n_boot, d.shape[0]))
    return d[idx].mean(axis=1)


def paired_summary(d_a, d_b, n_boot=10000, seed=0):
    """Mean of the per-batch difference a - b, its percentile bootstrap 95%
    interval and the paired t statistic with its one-sided p (H1: a < b)."""
    from scipy import stats
    x = np.asarray(d_a, np.float64) - np.asarray(d_b, np.float64)
    n = len(x)
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    bm = boot_means(x, n_boot, seed)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    if se and se > 0:
        t = m / se
        p = float(stats.t.cdf(t, df=n - 1))
    else:
        t, p = float("nan"), float("nan")
    return {"mean": m, "ci": [float(lo), float(hi)], "se": se, "t": t,
            "p_one_sided_less": p, "max_abs": float(np.abs(x).max())}


def J_terms(dL, L0, KL, rep, Ceff, gamma, cfg=None):
    """J of eq. (3) and its parts, with the constants of otbli.config.GateConfig
    (the single source used by otdepth.select_gamma)."""
    cfg = cfg or od._paper_gate_config()
    loss = cfg.lam_L * dL / (abs(L0) + cfg.eps_L)
    kl = cfg.lam_KL * KL / cfg.eps_KL
    rp = cfg.lam_rep * rep / cfg.eps_rep
    ef = cfg.lam_eff * Ceff / cfg.eps_eff
    g2 = cfg.lam_gamma * gamma * gamma
    return {"J": loss + kl + rp + ef + g2, "loss": loss, "KL": kl, "rep": rp,
            "eff": ef, "gamma2": g2}


@torch.no_grad()
def eval_gammas(model, pool, base_losses, base_probes, i, cand, gammas, device,
                kl_probe_batches=1, capture=None):
    """otdepth.eval_candidate without the C_eff timing passes.

    Same insertion (otdepth.inserted / GatedBlock), same per-batch loss
    (otdepth.batch_nll), KL and drift on the first kl_probe_batches batches
    exactly as eval_candidate computes them. Returns (records, diffs) with
    records[str(gamma)] = {gamma, loss, dL_raw, KL, rep} and diffs[k, b] the
    paired per-batch loss change at gammas[k].

    capture: optional (gamma, batch) at which the block's update
    G(h) - h is stored (float32, on the CPU) and returned as a third value.
    """
    nb = pool.shape[0]
    diffs = np.zeros((len(gammas), nb))
    records = {}
    captured = None
    store = {}

    def hook(module, args, kwargs, output):
        h = args[0] if args else kwargs["hidden_states"]
        out = output[0] if isinstance(output, tuple) else output
        store["delta"] = ((out - h) / module.gamma).float().cpu()

    with od.inserted(model, i, cand, 0.0) as gate:
        for gi, g in enumerate(gammas):
            g = float(g)
            if g == 0.0:
                raise ValueError("gamma = 0 needs no evaluation")
            gate.gamma = g
            gate.reset_probe()
            kls, losses = [], []
            for b in range(nb):
                gate.record = b < kl_probe_batches
                handle = None
                if capture is not None and capture == (g, b):
                    handle = gate.register_forward_hook(hook, with_kwargs=True)
                loss, logits = od.batch_nll(model, pool[b], device)
                if handle is not None:
                    handle.remove()
                    captured = store.pop("delta")
                losses.append(loss)
                if b < kl_probe_batches:
                    kls.append(od.kl_vs_base(logits, base_probes[b]))
                del logits
                gate.record = False
            losses = np.array(losses)
            diffs[gi] = losses - base_losses
            rep = gate.drift_num / max(gate.drift_den, 1e-12)
            records[f"{g}"] = {"gamma": g, "loss": float(losses.mean()),
                               "dL_raw": float(diffs[gi].mean()),
                               "KL": float(np.mean(kls)), "rep": rep}
    if capture is not None:
        return records, diffs, captured
    return records, diffs


@torch.no_grad()
def capture_update(model, batch, i, cand, device, gamma=1.0):
    """G(h) - h of the inserted block on one batch (float32, CPU)."""
    store = {}

    def hook(module, args, kwargs, output):
        h = args[0] if args else kwargs["hidden_states"]
        out = output[0] if isinstance(output, tuple) else output
        store["delta"] = ((out - h) / module.gamma).float().cpu()

    with od.inserted(model, i, cand, gamma) as gate:
        handle = gate.register_forward_hook(hook, with_kwargs=True)
        x = batch.to(device)
        model(x)
        handle.remove()
    return store["delta"]


def rel_diff(a, b):
    """||a - b|| / ||b|| over all elements (float64 accumulation)."""
    a = a.double()
    b = b.double()
    nb = b.norm()
    return float(((a - b).norm() / nb).item()) if nb > 0 else float("nan")
