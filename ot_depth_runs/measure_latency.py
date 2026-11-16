#!/usr/bin/env python3
"""R2: latency term of C_eff for one candidate.

Builds the candidate exactly as run_screen.py does (od.build_candidate with the
same tau/seed/barycenter defaults), inserts it with od.inserted(), and times a
forward pass over --n-batches selection batches at gamma=0 (A) and gamma=1 (B):
--warmup untimed A/B repetitions first, then --reps timed repetitions in
alternating order A,B,A,B,...; the median of each arm is kept.

Writes one JSON with
  param_frac        n_params(candidate) / n_params(model with candidate inserted),
                    as in od._efficiency_cost
  lat_frac          max(median_B - median_A, 0) / median_A  (same clipping as
                    od._efficiency_cost)
  C_eff_as_coded    od._efficiency_cost(...) called unchanged, right after
                    insertion, as eval_candidate does
  C_eff_corrected   0.75 * param_frac + 0.25 * lat_frac

and, as additional diagnostics (not part of the R2 specification):
  lat_frac_vs_base  (median_B - median_base) / median_base, where "base" is the
                    model WITHOUT the inserted block. GatedBlock.forward runs the
                    candidate block at every gamma (gamma only scales its
                    residual delta), so gamma=0 and gamma=1 have the same
                    compute and lat_frac (B vs A) is expected to be ~0; the
                    latency the extra block adds is measured against base.
  C_eff_vs_base     0.75 * param_frac + 0.25 * lat_frac_vs_base

usage:
  python3 measure_latency.py --model-key gpt2-large --construction copy_next \
      --position 34 --pool pools/pool_A.jsonl --device cuda \
      --out runs/r2_latency/gpt2-large_copy_next_p34.json
"""
import argparse
import json
import os
import statistics
import time

import torch

import otdepth as od


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--construction", default="barycenter",
                    choices=["barycenter", "hard_ot", "copy_next", "copy_prev",
                             "naive", "random"])
    ap.add_argument("--position", type=int, required=True,
                    help="0-indexed left block i; candidate goes after block i")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--pool", default="pools/pool_A.jsonl")
    ap.add_argument("--n-batches", type=int, default=5,
                    help="batches per timed forward pass (od._efficiency_cost "
                         "uses 5)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--bary-eta", type=float, default=0.05)
    ap.add_argument("--bary-rounds", type=int, default=25)
    ap.add_argument("--bary-iters", type=int, default=80)
    ap.add_argument("--cost-norm", default="mean", choices=["mean", "none"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def _sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def fwd_time(model, batches, device):
    _sync(device)
    t0 = time.perf_counter()
    for b in batches:
        model(input_ids=b.to(device), use_cache=False)
    _sync(device)
    return time.perf_counter() - t0


def main():
    a = parse_args()
    t_start = time.time()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    bary = dict(eta=a.bary_eta, rounds=a.bary_rounds,
                sinkhorn_iters=a.bary_iters, cost_norm=a.cost_norm)

    model, tok = od.load_model(a.model_key, a.revision, a.dtype, a.device)
    n_blocks = len(od.get_blocks(model))
    if not 0 <= a.position < n_blocks - 1:
        raise SystemExit(f"--position {a.position} outside [0, {n_blocks - 2}]")
    pool = od.pack_pool(a.pool, tok, a.n_batches)
    batches = [pool[b] for b in range(pool.shape[0])]

    cand = od.build_candidate(model, a.position, a.construction, a.tau, a.seed,
                              bary, verbose=True)

    # C_eff exactly as coded (eval_candidate calls it right after insertion)
    with od.inserted(model, a.position, cand, 0.0) as gate:
        c_eff_as_coded = float(od._efficiency_cost(model, cand, gate, pool,
                                                   a.device))
        n_cand = sum(p.numel() for p in cand.parameters())
        n_model = sum(p.numel() for p in model.parameters())
    param_frac = n_cand / max(n_model, 1)

    def one_round(timed):
        """base (no insertion), then A (gamma=0), then B (gamma=1)."""
        tb = fwd_time(model, batches, a.device)
        with od.inserted(model, a.position, cand, 0.0) as g:
            g.gamma = 0.0
            ta = fwd_time(model, batches, a.device)
            g.gamma = 1.0
            tb1 = fwd_time(model, batches, a.device)
        return (tb, ta, tb1) if timed else None

    for _ in range(a.warmup):
        one_round(False)
    t_base, t_a, t_b = [], [], []
    for _ in range(a.reps):
        tb, ta, tb1 = one_round(True)
        t_base.append(tb)
        t_a.append(ta)
        t_b.append(tb1)

    m_base = statistics.median(t_base)
    m_a = statistics.median(t_a)
    m_b = statistics.median(t_b)
    lat_frac_raw = (m_b - m_a) / max(m_a, 1e-9)
    lat_frac = max(m_b - m_a, 0.0) / max(m_a, 1e-9)
    lat_frac_vs_base = (m_b - m_base) / max(m_base, 1e-9)

    res = dict(
        model=od.MODELS.get(a.model_key, a.model_key), model_key=a.model_key,
        revision=a.revision, construction=a.construction, position=a.position,
        pair=f"F{a.position + 1},F{a.position + 2}", blocks=n_blocks,
        pool=a.pool, pool_sha256=od.sha256_file(a.pool),
        n_batches=a.n_batches, batch_shape=list(pool.shape[1:]),
        warmup=a.warmup, reps=a.reps,
        order="per rep: base (no insertion), A (gamma=0), B (gamma=1)",
        times_base_s=t_base, times_gamma0_s=t_a, times_gamma1_s=t_b,
        median_base_s=m_base, median_gamma0_s=m_a, median_gamma1_s=m_b,
        n_params_candidate=n_cand, n_params_model_with_candidate=n_model,
        param_frac=param_frac,
        lat_frac=lat_frac, lat_frac_raw=lat_frac_raw,
        C_eff_as_coded=c_eff_as_coded,
        C_eff_corrected=0.75 * param_frac + 0.25 * lat_frac,
        lat_frac_vs_base=lat_frac_vs_base,
        C_eff_vs_base=0.75 * param_frac + 0.25 * lat_frac_vs_base,
        EPS_EFF=od.EPS_EFF,
        device=(torch.cuda.get_device_name(0)
                if a.device.startswith("cuda") else a.device),
        dtype=a.dtype, torch=torch.__version__,
        wallclock_s=time.time() - t_start,
    )
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{a.model_key}{'@' + a.revision if a.revision else ''} "
          f"{a.construction}@{a.position}: param_frac={param_frac:.4f} "
          f"lat_frac(B vs A)={lat_frac:.4f} (raw {lat_frac_raw:+.4f}) "
          f"lat_frac_vs_base={lat_frac_vs_base:+.4f} "
          f"C_eff as_coded={c_eff_as_coded:.4f} corrected="
          f"{res['C_eff_corrected']:.4f} vs_base={res['C_eff_vs_base']:.4f} "
          f"-> {a.out}")


if __name__ == "__main__":
    main()
