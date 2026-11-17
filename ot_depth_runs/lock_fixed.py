#!/usr/bin/env python3
"""R1b: save the pre-specified loss-only candidate (review/r1b/PLAN.md).

copy_next at i = 34 of gpt2-large (inserted between F35 and F36, a copy of
F36), gate gamma = 0.1 FIXED IN ADVANCE, built exactly as run_screen.py does
(od.build_candidate) and saved with od.save_locked for a single evaluation by
run_final_pool.py. This is not a selection by J and evaluates nothing.

The test parameters are constants matching the plan; only where/how the model
is loaded can be set. An existing candidate file is never overwritten.

usage:  python3 lock_fixed.py --device cuda --out runs/r1b_locked
"""
import argparse
import hashlib
import os

import torch

import otdepth as od

# ---- fixed by review/r1b/PLAN.md (commit 7d37f8c) --------------------------
MODEL_KEY = "gpt2-large"
REVISION = None
CONSTRUCTION = "copy_next"
I = 34                      # 0-indexed left block -> pair (F35, F36)
GAMMA = 0.1
TAU = 0.5                   # run_screen.py defaults (unused by copy_next)
SEED = 0
SELECTED_BY = ("pre-specified loss-only secondary analysis "
               "(review/r1b/PLAN.md), not J")
PLAN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "review", "r1b", "PLAN.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="runs/r1b_locked")
    a = ap.parse_args()

    path = os.path.join(a.out, f"{CONSTRUCTION}.pt")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; refusing to overwrite the locked "
                         "candidate (PLAN: exactly one evaluation)")
    plan_sha = (hashlib.sha256(open(PLAN, "rb").read()).hexdigest()
                if os.path.exists(PLAN) else None)

    model, _ = od.load_model(MODEL_KEY, REVISION, a.dtype, a.device)
    blocks = od.get_blocks(model)
    cand = od.build_candidate(model, I, CONSTRUCTION, TAU, SEED, None)

    # copy_next must be an exact copy of block i+1 (F36)
    ref = blocks[I + 1].state_dict()
    same = all(torch.equal(v, ref[k]) for k, v in cand.state_dict().items())
    if not same or cand.state_dict().keys() != ref.keys():
        raise SystemExit("candidate is not an exact copy of block i+1; not saved")

    od.save_locked(path, MODEL_KEY, REVISION, I, CONSTRUCTION, GAMMA, TAU, SEED,
                   cand, extra={"selected_by": SELECTED_BY,
                                "plan": "review/r1b/PLAN.md",
                                "plan_sha256": plan_sha,
                                "gamma_fixed_in_advance": True,
                                "n_blocks": len(blocks)})
    print(f"saved {path}: {MODEL_KEY} {CONSTRUCTION} i={I} "
          f"(F{I + 1},F{I + 2}) gamma={GAMMA} | {SELECTED_BY} | "
          f"plan sha256={plan_sha[:16] if plan_sha else 'NOT FOUND'}")


if __name__ == "__main__":
    main()
