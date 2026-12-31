"""Finite entropic iteration for a free-support barycenter of two measures.

Each round alternates log-domain Sinkhorn steps with a support update.
Each transport cost is normalised separately at the current support.
The reference runs use tau = 1/2, eta_b = 0.05, 25 rounds and 80 Sinkhorn
iterations per plan. These settings provide no optimality guarantee.
"""
import torch

from .sinkhorn import pairwise_sq_dists, sinkhorn_log


@torch.no_grad()
def free_support_barycenter(X: torch.Tensor, Y: torch.Tensor, tau: float,
                            eta: float, n_rounds: int = 25,
                            n_sinkhorn: int = 80, tol: float = 0.0,
                            verbose: bool = False) -> torch.Tensor:
    """Return m estimated support atoms for weights (1-tau, tau).

    X and Y have shapes [m, d] and [n, d] with uniform masses and n >= m.
    For equal widths the initial support is (1-tau) X + tau Y, pairing
    the supplied descriptors by index. For n > m a random subset of m
    rows of Y is used. In SwiGLU, averaging normalised descriptors can
    differ from the raw parameter average used by the naive baseline.

    The update divides by the weighted column masses of the two plans,
    floored at 1e-30. The diagnostic used by verbose and tol is their
    weighted transport cost before the update, excluding entropy. Neither
    this diagnostic nor the unregularised barycenter objective is guaranteed
    to decrease. The exact assignment comparison with the identity pairing
    does not extend to this finite iteration.
    """
    m, n = X.shape[0], Y.shape[0]
    dev, dt = X.device, X.dtype
    a = torch.full((m,), 1.0 / m, device=dev, dtype=dt)
    b = torch.full((n,), 1.0 / n, device=dev, dtype=dt)
    k = m                                             # support size n_b
    if n == m:
        Z = ((1.0 - tau) * X + tau * Y).clone()
    else:  # unequal widths: seed from a random subset of Y (not hit for Pythia)
        idx = torch.randperm(n, device=dev)[:k]
        Z = ((1.0 - tau) * X + tau * Y[idx]).clone()

    prev_obj = None
    for r in range(n_rounds):
        Cm = pairwise_sq_dists(X, Z)                  # [m, k]
        Cp = pairwise_sq_dists(Y, Z)                  # [n, k]
        Pm = sinkhorn_log(a, torch.full((k,), 1.0 / k, device=dev, dtype=dt), Cm, eta, n_sinkhorn)
        Pp = sinkhorn_log(b, torch.full((k,), 1.0 / k, device=dev, dtype=dt), Cp, eta, n_sinkhorn)
        obj = ((1.0 - tau) * (Pm * Cm).sum() + tau * (Pp * Cp).sum()).item()
        # support update, eq. (3.18) (actual column masses used for stability)
        col = ((1.0 - tau) * Pm.sum(dim=0) + tau * Pp.sum(dim=0)).clamp_min(1e-30)
        Z = ((1.0 - tau) * (Pm.T @ X) + tau * (Pp.T @ Y)) / col[:, None]
        if verbose:
            print(f"    [bary] round {r + 1:02d}/{n_rounds}  transport obj = {obj:.6e}")
        if prev_obj is not None and tol > 0.0 and abs(prev_obj - obj) <= tol * max(1.0, abs(prev_obj)):
            break
        prev_obj = obj
    return Z
