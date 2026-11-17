#!/usr/bin/env python3
"""Build and save the locked GPT-2 Large candidates at (F12,F13).

gamma for each construction is now determined DYNAMICALLY by the corrected
od.select_gamma() (full J-objective, eq. 3.41/3.43/3.47) -- not a hardcoded
value. The earlier hardcoded set (copy_next=0.5, hard_ot=0.5, barycenter=0.3,
naive=0.3) was traced to the pre-fix loss-only selection heuristic; the
barycenter=0.3 entry specifically DOES have a real, disjoint-pool confirmation
on file (~/otbli/results/gpt2_confirmation_f12_f13_g03/), but recomputing J
from that confirmation's own numbers gives J(0.3) = +7.6e-3 > J(0) = 0 -- it
would never have been selected by the real objective in the first place.
Decision: do not carry it forward. Nothing is locked unless select_gamma()
itself returns gamma* > 0 at this position, so this script now can only ever
produce candidates that are consistent with the corrected screening.
"""
import argparse
import json
import os

import numpy as np
import torch

import otdepth as od

I_LOCK = 11    # 0-indexed left block -> pair (F12, F13)


def _records_with_J(rec, gamma_star):
    """Per-gamma records plus J, computed with the same formula and constants
    as od.select_gamma (whose J is a nested function there). Saved for the
    record only; selection and locking use od.select_gamma unchanged.
    'J_reproduces_select_gamma' re-applies select_gamma's rules (feasible set,
    argmin J, smallest-gamma tie-break, materiality) to these J values and
    checks that they give the same gamma*."""
    cfg = od._paper_gate_config()
    L0 = rec.get("0.0", {}).get("loss", None)
    eps_L = abs(L0) + cfg.eps_L if L0 is not None else cfg.eps_L

    def J(r):
        g = r["gamma"]
        return (cfg.lam_L * (r["dL_raw"] / eps_L)
                + cfg.lam_KL * r["KL"] / cfg.eps_KL
                + cfg.lam_rep * r["rep"] / cfg.eps_rep
                + cfg.lam_eff * r["Ceff"] / cfg.eps_eff
                + cfg.lam_gamma * g * g)

    out = {k: dict(v, J=float(J(v))) for k, v in rec.items()}
    feas = [r for r in out.values() if r["feasible"]]
    g_chk = 0.0
    if feas:
        j_min = min(r["J"] for r in feas)
        g_hat = min(r["gamma"] for r in feas if r["J"] == j_min)
        r_hat = next(r for r in feas if r["gamma"] == g_hat)
        if g_hat > 0.0 and r_hat["dL_raw"] < -cfg.delta:
            g_chk = g_hat
    return out, bool(g_chk == gamma_star)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", default="gpt2-large")
    ap.add_argument("--i", type=int, default=I_LOCK)
    ap.add_argument("--constructions", default="copy_next,hard_ot,barycenter,naive")
    ap.add_argument("--pool", required=True,
                    help="selection pool .jsonl -- gamma* is determined on THIS "
                         "pool via od.eval_candidate/od.select_gamma, not assumed")
    ap.add_argument("--grid", default=None,
                    help="comma-separated gamma grid; default od.FULL_GRID")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--kl-probe-batches", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="runs/locked_gpt2")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    grid = [float(x) for x in args.grid.split(",")] if args.grid else od.FULL_GRID

    model, tok = od.load_model(args.model_key, None, args.dtype, args.device)
    pool = od.pack_pool(args.pool, tok, 25)
    base_losses, probes = od.base_pass(model, pool, args.device, args.kl_probe_batches)

    print(f"determining gamma* dynamically at i={args.i} (F{args.i+1},F{args.i+2}) "
          f"on pool={args.pool}\n")

    locked, skipped = [], []
    for c in args.constructions.split(","):
        cand = od.build_candidate(model, args.i, c, args.tau, seed=0,
                                  bary_kwargs=od.BARY_DEFAULTS if c == "barycenter"
                                  else None, verbose=True)
        rec, diffs = od.eval_candidate(model, pool, base_losses, probes, args.i,
                                       cand, grid, args.device, args.kl_probe_batches)
        gamma, dL = od.select_gamma(rec)
        # ---- record keeping only (does not affect selection or locking) ----
        rec_j, j_ok = _records_with_J(rec, gamma)
        with open(os.path.join(args.out, f"records_{c}.json"), "w") as f:
            json.dump(dict(model_key=args.model_key, i=args.i,
                           pair=f"F{args.i+1},F{args.i+2}", construction=c,
                           pool=args.pool, pool_sha256=od.sha256_file(args.pool),
                           grid=grid, gamma_star=gamma, dL_at_gamma_star=dL,
                           J_reproduces_select_gamma=j_ok,
                           records=rec_j), f, indent=1)
        np.save(os.path.join(args.out, f"diffs_{c}.npy"), diffs)  # [len(grid), n_batches]
        if gamma == 0.0:
            print(f"  {c:<12s} gamma*=0.0 (safe fallback) -> NOT locked "
                  f"(nothing here clears the pre-registered objective)")
            skipped.append(c)
            del cand
            continue
        path = os.path.join(args.out, f"{c}.pt")
        od.save_locked(path, args.model_key, None, args.i, c, gamma, args.tau, 0,
                       cand, extra={"source": "rebuilt", "dL_at_selection": dL,
                                   "selected_by": "od.select_gamma (eq 3.41/3.43/3.47)"})
        print(f"  {c:<12s} gamma*={gamma} dL={dL:+.4e} -> saved {path}")
        locked.append(c)
        del cand

    print(f"\nlocked: {locked if locked else 'NONE'}   skipped (gamma*=0): {skipped}")
    if not locked:
        print("\nNo construction cleared the selection objective at this position.\n"
              "This is itself the E1 result for gpt2-large @ (F12,F13): report the "
              "null across constructions rather than proceeding to lock/confirm.")


if __name__ == "__main__":
    main()
