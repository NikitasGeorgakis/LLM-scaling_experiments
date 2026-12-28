"""R10 arms (review/r10/PLAN.md): the two computations of the barycenter of
eq. (2) of the paper, for every architecture, next to the two baselines.

  hard_ot     exact solution: minimum-cost one-to-one matching of the MLP units
              of the two neighbouring blocks, then the matched midpoints
              (otdepth.hard_ot_match, scipy linear_sum_assignment).
  barycenter  entropic free-support iteration started from the index-wise
              average (otdepth.free_support_barycenter), as in every earlier
              screen.
  naive       index-wise average, no matching.
  copy_next   copy of the next block.

Coordinates of the MLP units, the same for both computations:
  * GELU blocks (GPT-2, Pythia): otdepth.mlp_descriptors. Both arms are built
    by otdepth.build_candidate, i.e. by the code of the earlier screens.
  * SwiGLU blocks (Llama): the gauge-fixed coordinates of R8
    (r8_constructions.gauge_fixed_descriptors). barycenter is R8's arm,
    unchanged; hard_ot is the exact variant of R9 (r9_perm.py, "hard").

No existing file is changed. Evaluation, selection and locking are done by
run_screen_r10.py with otdepth's functions.
"""
import copy
import time

import torch

import otdepth as od
import r8_constructions as r8

ARMS = ("hard_ot", "barycenter", "naive", "copy_next")


def build_hard_ot_gf(model, i, tau=0.5, verbose=False):
    """Exact barycenter of two SwiGLU blocks in gauge-fixed coordinates."""
    if od.arch_of(model) != "llama":
        raise ValueError("gauge-fixed hard_ot is defined for gated (llama) MLPs")
    blocks = od.get_blocks(model)
    blk_i, blk_j = blocks[i], blocks[i + 1]
    cand = copy.deepcopy(blk_i)
    od._interp_all(cand, blk_i, blk_j, tau)        # attention, norms (and MLP)
    X1 = r8.gauge_fixed_descriptors(blk_i)
    X2 = r8.gauge_fixed_descriptors(blk_j)
    t0 = time.time()
    sigma = od.hard_ot_match(X1, X2)
    Z = (1 - tau) * X1 + tau * X2[sigma]
    if verbose:
        print(f"    hard_ot(gauge-fixed) i={i}: {time.time()-t0:.1f}s")
    od.write_descriptors(cand, "llama", Z)         # MLP overwritten with Z
    return cand


class R10Builder(r8.R8Builder):
    """R8Builder with the hard_ot arm and with GELU architectures."""

    def build(self, i, arm):
        arch = od.arch_of(self.model)
        if arm in ("naive", "copy_next") or (arm == "barycenter"
                                             and arch == "llama"):
            return super().build(i, arm)           # R8's code, unchanged
        t0 = time.time()
        if arm == "hard_ot" and arch == "llama":
            cand = build_hard_ot_gf(self.model, i, self.tau, self.verbose)
        elif arm in ("hard_ot", "barycenter"):
            # GELU blocks: the construction code of run_screen.py
            cand = od.build_candidate(self.model, i, arm, self.tau, 0,
                                      self.bary_kwargs, verbose=self.verbose)
            if self.verbose and arm == "hard_ot":
                print(f"    hard_ot i={i}: {time.time()-t0:.1f}s")
        else:
            raise ValueError(f"unknown arm {arm}")
        for n, p in cand.named_parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError(f"{arm} at i={i}: non-finite values in {n}")
        cand.eval()
        for p in cand.parameters():
            p.requires_grad_(False)
        return cand
