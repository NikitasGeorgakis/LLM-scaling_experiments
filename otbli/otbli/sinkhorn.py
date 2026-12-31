"""Entropy-regularised optimal transport in the log domain.

Direct evaluation of the Gibbs kernel can underflow for large costs.
Log-domain updates reduce this risk. The final exponentiation can still
round small entries to zero.
"""
import torch


@torch.no_grad()
def pairwise_sq_dists(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Squared-Euclidean ground cost c(x, y) = ||x - y||^2 (L_b = I), eq. (3.12)."""
    x2 = (X * X).sum(dim=1, keepdim=True)          # [m, 1]
    y2 = (Y * Y).sum(dim=1, keepdim=True).T        # [1, n]
    C = x2 + y2 - 2.0 * (X @ Y.T)
    return C.clamp_min_(0.0)


@torch.no_grad()
def sinkhorn_log(a: torch.Tensor, b: torch.Tensor, C: torch.Tensor,
                 eta: float, n_iters: int) -> torch.Tensor:
    """Approximate the entropic transport plan for positive probability vectors.

    For eta > 0 the target minimises <P, C~> + eta * KL(P || a b^T)
    subject to P >= 0, P 1 = a and P^T 1 = b, with
    C~ = C / max(mean(C), 1e-30). At fixed eta this normalisation
    changes the effective regularisation in the original cost units.
    It can change the plan and hence the subsequent support update.

    Return the dense plan after n_iters iterations. No marginal-residual
    test is applied.
    """
    scale = C.mean().clamp_min(1e-30)
    M = -(C / scale) / eta                          # log Gibbs kernel
    log_a, log_b = a.log(), b.log()
    f = torch.zeros_like(a)
    g = torch.zeros_like(b)
    for _ in range(n_iters):
        # f_i = -eta * logsumexp_j[ (g_j - C_ij)/eta + log b_j ]
        f = -eta * torch.logsumexp(M + (g / eta + log_b)[None, :], dim=1)
        # g_j = -eta * logsumexp_i[ (f_i - C_ij)/eta + log a_i ]
        g = -eta * torch.logsumexp(M.T + (f / eta + log_a)[None, :], dim=1)
    logP = M + (f / eta + log_a)[:, None] + (g / eta + log_b)[None, :]
    return logP.exp()
