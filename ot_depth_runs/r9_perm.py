#!/usr/bin/env python3
"""R9a: does the implemented barycenter depend on how the units are numbered?
(review/r9/PLAN.md, item 1; external review of 14 Dec 2026, p. 3)

At each requested position i (block inserted between blocks i and i+1,
0-indexed) the script builds:

  prod         the production barycenter, exactly as the screens built it
               (otdepth.build_candidate 'barycenter'; for Llama-family models
               r8_constructions.build_barycenter_gf): entropic Sinkhorn with
               the index-wise initialisation Z0 = (1-tau) X_i + tau X_{i+1}
  perm<s>      the same algorithm after a random relabelling pi_s of the MLP
               units of block i+1 (X_{i+1} -> X_{i+1}[pi_s]): a reparameter-
               isation that leaves block i+1's function unchanged
  init_x1      the same algorithm started from Z0 = X_i (order-independent)
  init_x1_perm the same with X_{i+1}[pi_1] (invariance check)
  init_hard    the same algorithm started from the exact barycenter
  hard         the exact barycenter: one-to-one assignment, then midpoint
               (otdepth.hard_ot_match, as the hard_ot construction)
  hard_perm    the same with X_{i+1}[pi_1] (invariance check)
  naive        the index-wise average (otdepth.build_candidate 'naive')

and reports, for each: the exact value of the barycenter objective (2)
(exact W2 by linear assignment) against its minimum D^2/4; the atoms' mean
squared norm and spread relative to the two layers; the marginal errors and
the effective number of sources of the last Sinkhorn plans; the exact W2
distance between the measures of related variants; the change of the
block's update G(h) - h on one batch at gamma = 1; and dL, KL and D_rep at
the requested gates on the selection pool, paired with prod. The production
variant is compared with a stored screen (--ref-npz) batch by batch.

Attention, norms and biases are interpolated index-wise in every variant, as
in the screens; only the MLP units differ.

usage (from ot_depth_runs/):
  python3 r9_perm.py --model-key gpt2-large --positions 11,16 \
      --pool pools/pool_A.jsonl --ref-npz runs/r2_e5_poolA/screen.npz \
      --ref-summary runs/r2_e5_poolA/summary.json --out runs/r9/perm/gpt2-large
"""
import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import otdepth as od
import r9_common as rc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
from ceff import of as ceff_of  # noqa: E402

VARIANTS_EVAL = ("prod", "perm1", "perm2", "init_x1", "init_hard", "hard", "naive")


# ---------------------------------------------------------------------------
# descriptors and candidates
# ---------------------------------------------------------------------------

def descriptors(block, arch):
    if arch == "llama":
        import r8_constructions as r8
        return r8.gauge_fixed_descriptors(block)
    return od.mlp_descriptors(block, arch)


def production_barycenter(model, i, arch, tau, bary):
    if arch == "llama":
        import r8_constructions as r8
        return r8.build_barycenter_gf(model, i, tau, bary)
    return od.build_candidate(model, i, "barycenter", tau=tau, seed=0,
                              bary_kwargs=bary)


def candidate_from_Z(model, i, arch, Z, tau):
    """Same steps as the production builders after the barycenter: every
    tensor interpolated index-wise, then the MLP overwritten with Z."""
    blocks = od.get_blocks(model)
    blk_i, blk_j = blocks[i], blocks[i + 1]
    cand = copy.deepcopy(blk_i)
    od._interp_all(cand, blk_i, blk_j, tau)
    od.write_descriptors(cand, arch, Z)
    cand.eval()
    for p in cand.parameters():
        p.requires_grad_(False)
    return cand


# ---------------------------------------------------------------------------
# barycenter with diagnostics (same arithmetic as otdepth.free_support_barycenter)
# ---------------------------------------------------------------------------

@torch.no_grad()
def plan_diag(P, X, Y):
    n_r, n_c = P.shape
    rs, cs = P.sum(1), P.sum(0)
    B = P / cs.clamp_min(1e-38)[None, :]
    ipr = 1.0 / (B * B).sum(0).clamp_min(1e-38)
    C = od._sqdist(X, Y)
    return {"row_marginal_maxdev": float((rs * n_r - 1).abs().max()),
            "col_marginal_maxdev": float((cs * n_c - 1).abs().max()),
            "eff_sources_median": float(ipr.median()),
            "eff_sources_min": float(ipr.min()),
            "eff_sources_max": float(ipr.max()),
            "transport_cost": float((P * C).sum()),
            "mass": float(P.sum())}


@torch.no_grad()
def bary_diag(X1, X2, tau=0.5, eta=0.05, rounds=25, sinkhorn_iters=80,
              cost_norm="mean", Z0=None):
    """otdepth.free_support_barycenter, with an optional initialisation and
    the diagnostics of the last round's plans. With Z0=None the returned
    atoms are those of the production function (checked in test_r9.py)."""
    n = X1.shape[0]
    Y = (1 - tau) * X1 + tau * X2 if Z0 is None else Z0.clone()
    diag = {}
    for r in range(rounds):
        P1 = od.sinkhorn_plan(X1, Y, eta, sinkhorn_iters, cost_norm)
        P2 = od.sinkhorn_plan(X2, Y, eta, sinkhorn_iters, cost_norm)
        if r == rounds - 1:
            diag = {"plan_i": plan_diag(P1, X1, Y),
                    "plan_next": plan_diag(P2, X2, Y)}
        Y = n * ((1 - tau) * (P1.t() @ X1) + tau * (P2.t() @ X2))
        del P1, P2
    return Y, diag


# ---------------------------------------------------------------------------
# exact W2 by linear assignment (scipy releases the GIL: threads run in parallel)
# ---------------------------------------------------------------------------

def cost64(A, B):
    """Squared Euclidean cost in float64 on the tensors' device, as numpy."""
    A = A.double()
    B = B.double()
    C = (A * A).sum(1, keepdim=True) + (B * B).sum(1)[None, :] - 2.0 * (A @ B.t())
    return C.clamp_min_(0).cpu().numpy()


def lap_value(C):
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())


def geometry(Z, X1, X2, Zinit=None):
    """Atom norms and spread relative to the two layers' (mean of the two),
    and the relative distance of the atoms from the run's initialisation."""
    def msq(A):
        return float((A.double() ** 2).sum(1).mean())

    def spread(A):
        A = A.double()
        return float(((A - A.mean(0, keepdim=True)) ** 2).sum(1).mean())

    ref_sq = 0.5 * msq(X1) + 0.5 * msq(X2)
    ref_sp = 0.5 * spread(X1) + 0.5 * spread(X2)
    return {"mean_sq_norm": msq(Z), "mean_sq_norm_ratio": msq(Z) / ref_sq,
            "spread": spread(Z), "spread_ratio": spread(Z) / ref_sp,
            "rel_dist_to_init": (None if Zinit is None
                                 else rc.rel_diff(Z, Zinit))}


# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--positions", required=True, help="comma list, 0-indexed")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-batches", type=int, default=25)
    ap.add_argument("--batch-seqs", type=int, default=od.BATCH_SEQS)
    ap.add_argument("--seq-len", type=int, default=od.SEQ_LEN)
    ap.add_argument("--gammas", default="0.1,0.2,0.5,1.0")
    ap.add_argument("--perm-seeds", default="1,2")
    ap.add_argument("--ref-npz", default=None,
                    help="stored screen.npz with these positions on this pool")
    ap.add_argument("--ref-summary", default=None,
                    help="stored summary.json of the same run (C_eff, L0)")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--bary-eta", type=float, default=0.05)
    ap.add_argument("--bary-rounds", type=int, default=25)
    ap.add_argument("--bary-iters", type=int, default=80)
    ap.add_argument("--cost-norm", default="mean", choices=["mean", "none"])
    ap.add_argument("--lap-threads", type=int, default=8)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main():
    a = parse_args()
    t_start = time.time()
    started = rc.utcnow()
    os.makedirs(a.out, exist_ok=True)
    gammas = [float(x) for x in a.gammas.split(",")]
    seeds = [int(x) for x in a.perm_seeds.split(",")]
    if len(seeds) != 2:
        sys.exit("--perm-seeds takes exactly two seeds (perm1, perm2)")
    bary = dict(eta=a.bary_eta, rounds=a.bary_rounds,
                sinkhorn_iters=a.bary_iters, cost_norm=a.cost_norm)
    positions = [int(x) for x in a.positions.split(",")]

    model, tok = od.load_model(a.model_key, a.revision, a.dtype, a.device)
    arch = od.arch_of(model)
    blocks = od.get_blocks(model)
    n_blocks = len(blocks)
    pool = od.pack_pool(a.pool, tok, a.n_batches, a.batch_seqs, a.seq_len)
    base_losses, probes = od.base_pass(model, pool, a.device, 1)
    L0 = float(base_losses.mean())
    print(f"{a.model_key}@{a.revision} arch={arch} blocks={n_blocks} L0={L0:.6f} "
          f"pool={a.pool} sha256={rc.file_sha(a.pool)[:16]} "
          f"batches={tuple(pool.shape)}", flush=True)

    ref = None
    if a.ref_npz:
        z = np.load(a.ref_npz, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        ref = {"diffs": z["diffs"], "gammas": [float(g) for g in z["gammas"]],
               "positions": [int(p) for p in z["positions"]],
               "L0": meta.get("L0_sel"), "pool": meta.get("pool"),
               "sha256": rc.file_sha(a.ref_npz)}
        print(f"reference {a.ref_npz}: positions {ref['positions']}, "
              f"L0 {ref['L0']} (this run {L0!r}; equal={ref['L0'] == L0})",
              flush=True)
    ref_records, ref_hashes = None, None
    if a.ref_summary:
        _rs = json.load(open(a.ref_summary))
        ref_records = _rs.get("records")
        ref_hashes = _rs.get("cand_sha256")     # stored by the R8 runner only

    lap_pool = ThreadPoolExecutor(max_workers=max(1, a.lap_threads))
    out = {"script": "r9_perm.py", "args": vars(a), "started_utc": started,
           "env": rc.env_info(a.device), "git_head": rc.git_head(),
           "model": od.MODELS.get(a.model_key, a.model_key), "arch": arch,
           "blocks": n_blocks, "L0": L0, "pool_sha256": rc.file_sha(a.pool),
           "base_losses": base_losses.tolist(), "gammas": gammas,
           "reference": (None if ref is None else
                         {k: ref[k] for k in ("positions", "gammas", "L0",
                                              "pool", "sha256")}),
           "positions": {}}
    npz = {}

    for i in positions:
        t_pos = time.time()
        blk_i, blk_j = blocks[i], blocks[i + 1]
        X1 = descriptors(blk_i, arch).to(a.device)
        X2 = descriptors(blk_j, arch).to(a.device)
        m, D = X1.shape
        perms = {}
        for k, s in enumerate(seeds, start=1):
            g = torch.Generator(device="cpu").manual_seed(s)
            perms[k] = torch.randperm(m, generator=g).to(a.device)
        P = {"position": i, "pair": [i + 1, i + 2], "units": m, "dim": D,
             "perm_seeds": seeds}
        print(f"\n=== position {i} (block between {i + 1} and {i + 2}): "
              f"{m} units, descriptor dim {D}", flush=True)

        # ---- production candidate and its instrumented twin ----------------
        t0 = time.time()
        cand_prod = production_barycenter(model, i, arch, a.tau, bary)
        h_prod = rc.state_hash(cand_prod)
        Z, diag = {}, {}
        Z["prod"], diag["prod"] = bary_diag(X1, X2, a.tau, **bary)
        twin = candidate_from_Z(model, i, arch, Z["prod"], a.tau)
        P["prod_build_s"] = time.time() - t0
        P["prod_state_sha256"] = h_prod
        P["prod_state_identical_to_reference"] = (
            None if not ref_hashes or str(i) not in ref_hashes
            else ref_hashes[str(i)] == h_prod)
        P["instrumented_equals_production"] = rc.state_hash(twin) == h_prod
        del twin
        print(f"  prod built ({P['prod_build_s']:.0f}s); instrumented twin "
              f"identical: {P['instrumented_equals_production']}", flush=True)

        # ---- other atoms ------------------------------------------------------
        Z["index_midpoint"] = (1 - a.tau) * X1 + a.tau * X2
        for k in (1, 2):
            Z[f"perm{k}"], diag[f"perm{k}"] = bary_diag(X1, X2[perms[k]],
                                                        a.tau, **bary)
        Z["init_x1"], diag["init_x1"] = bary_diag(X1, X2, a.tau, **bary,
                                                  Z0=X1)
        Z["init_x1_perm"], diag["init_x1_perm"] = bary_diag(
            X1, X2[perms[1]], a.tau, **bary, Z0=X1)
        sigma = od.hard_ot_match(X1, X2)
        Z["hard"] = (1 - a.tau) * X1 + a.tau * X2[sigma]
        sigma_p = od.hard_ot_match(X1, X2[perms[1]])
        Z["hard_perm"] = (1 - a.tau) * X1 + a.tau * X2[perms[1]][sigma_p]
        Z["init_hard"], diag["init_hard"] = bary_diag(X1, X2, a.tau, **bary,
                                                      Z0=Z["hard"])
        P["hard_rematched_frac"] = float(
            (sigma != torch.arange(m, device=sigma.device)).float().mean())

        # ---- exact W2 values (CPU threads, overlapped with the GPU work) -------
        futs = {"D2": lap_pool.submit(lap_value, cost64(X1, X2))}
        for v in ("prod", "perm1", "init_x1", "init_hard", "hard"):
            futs[f"{v}|i"] = lap_pool.submit(lap_value, cost64(Z[v], X1))
            futs[f"{v}|next"] = lap_pool.submit(lap_value, cost64(Z[v], X2))
        for v, w in (("perm1", "prod"), ("perm2", "prod"),
                     ("init_x1_perm", "init_x1"), ("hard_perm", "hard")):
            futs[f"{v}~{w}"] = lap_pool.submit(lap_value, cost64(Z[v], Z[w]))

        inits = {"prod": Z["index_midpoint"],
                 "perm1": (1 - a.tau) * X1 + a.tau * X2[perms[1]],
                 "perm2": (1 - a.tau) * X1 + a.tau * X2[perms[2]],
                 "init_x1": X1, "init_x1_perm": X1, "init_hard": Z["hard"]}
        P["geometry"] = {v: geometry(Z[v], X1, X2, inits.get(v))
                         for v in Z if v != "index_midpoint"}
        P["geometry"]["index_midpoint"] = geometry(Z["index_midpoint"], X1, X2)
        del inits
        P["plans_last_round"] = diag
        P["index_coupling_D2"] = float(((X1.double() - X2.double()) ** 2)
                                       .sum(1).mean())

        # ---- candidates -------------------------------------------------------
        cands = {"prod": cand_prod}
        for v in ("perm1", "perm2", "init_x1", "init_x1_perm", "init_hard",
                  "hard", "hard_perm"):
            cands[v] = candidate_from_Z(model, i, arch, Z[v], a.tau)
        cands["naive"] = od.build_candidate(model, i, "naive", tau=a.tau)

        # ---- the block's update on one batch at gamma = 1 ----------------------
        upd = {v: rc.capture_update(model, pool[0], i, c, a.device, 1.0)
               for v, c in cands.items()}
        pairs = [("perm1", "prod"), ("perm2", "prod"), ("perm2", "perm1"),
                 ("init_x1_perm", "init_x1"), ("hard_perm", "hard"),
                 ("naive", "prod"), ("init_x1", "prod"), ("hard", "prod"),
                 ("init_hard", "hard"), ("init_hard", "prod")]
        P["update_rel_diff_gamma1"] = {f"{u}~{w}": rc.rel_diff(upd[u], upd[w])
                                       for u, w in pairs}
        P["update_norm_rel_to_prod"] = {
            v: float(upd[v].double().norm() / upd["prod"].double().norm())
            for v in upd}
        del upd

        # ---- dL, KL and D_rep at the requested gates ---------------------------
        recs, dif = {}, {}
        for v in VARIANTS_EVAL:
            t1 = time.time()
            recs[v], dif[v] = rc.eval_gammas(model, pool, base_losses, probes,
                                             i, cands[v], gammas, a.device)
            npz[f"diffs_p{i}_{v}"] = dif[v]
            print(f"  {v:10s} " + "  ".join(
                f"g={g:g}: dL={recs[v][f'{g}']['dL_raw']:+.3e}"
                for g in gammas) + f"  ({time.time() - t1:.0f}s)", flush=True)
        for c in cands.values():
            del c
        cands.clear()
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        P["records"] = recs
        P["paired_vs_prod"] = {
            v: {f"{g}": rc.paired_summary(dif[v][k], dif["prod"][k], a.boot,
                                          seed=1000 + i)
                for k, g in enumerate(gammas)}
            for v in VARIANTS_EVAL if v != "prod"}

        # ---- J with the C_eff of results/ceff.csv, or that of the run ----------
        ceff = ceff_of(a.model_key)
        table = ceff is not None
        if not table and ref_records and str(i) in ref_records:
            vals = [r["Ceff"] for g, r in ref_records[str(i)].items()
                    if float(g) > 0]
            ceff = float(vals[0]) if vals else None
        if ceff is None:
            with od.inserted(model, i, production_barycenter(
                    model, i, arch, a.tau, bary), 0.0) as gate:
                ceff = float(od._efficiency_cost(model, gate.block, gate, pool,
                                                 a.device))
            P["ceff_source"] = "measured"
        else:
            P["ceff_source"] = "results/ceff.csv" if table else a.ref_summary
        P["Ceff"] = ceff
        P["J"] = {v: {f"{g}": rc.J_terms(recs[v][f"{g}"]["dL_raw"], L0,
                                         recs[v][f"{g}"]["KL"],
                                         recs[v][f"{g}"]["rep"], ceff, g)
                      for g in gammas} for v in VARIANTS_EVAL}

        # ---- comparison with the stored screen ---------------------------------
        if ref is not None and i in ref["positions"]:
            pi = ref["positions"].index(i)
            chk = {}
            for k, g in enumerate(gammas):
                if g in ref["gammas"]:
                    rd = ref["diffs"][pi, ref["gammas"].index(g)]
                    chk[f"{g}"] = {"max_abs_diff": float(
                        np.abs(dif["prod"][k] - rd).max()),
                        "ref_mean": float(rd.mean()),
                        "this_mean": float(dif["prod"][k].mean())}
            P["reproduces_reference"] = chk
            worst = max((c["max_abs_diff"] for c in chk.values()), default=None)
            print(f"  prod vs stored screen: max |per-batch difference| = "
                  f"{worst}", flush=True)
        else:
            P["reproduces_reference"] = None

        # ---- collect the exact W2 values -------------------------------------
        W = {k: f.result() for k, f in futs.items()}
        D2 = W["D2"]
        obj = {}
        for v in ("prod", "perm1", "init_x1", "init_hard", "hard"):
            val = (1 - a.tau) * W[f"{v}|i"] + a.tau * W[f"{v}|next"]
            obj[v] = {"W2sq_to_i": W[f"{v}|i"], "W2sq_to_next": W[f"{v}|next"],
                      "objective": val,
                      "rel_gap_to_D2_over_4": (val - D2 / 4) / (D2 / 4)}
        P["D2"] = D2
        P["exact_objective"] = obj
        P["W2sq_between"] = {
            k: {"W2sq": W[k], "rel_to_mean_sq_norm":
                W[k] / P["geometry"][k.split("~")[1]]["mean_sq_norm"]}
            for k in W if "~" in k}
        P["seconds"] = time.time() - t_pos
        out["positions"][str(i)] = P
        print(f"  D^2/4 = {D2 / 4:.6g}; objective/(D^2/4) - 1: " + ", ".join(
            f"{v} {obj[v]['rel_gap_to_D2_over_4']:+.3f}" for v in obj),
            flush=True)
        print("  W2^2 between measures / mean |z|^2: " + ", ".join(
            f"{k} {v['rel_to_mean_sq_norm']:.3g}"
            for k, v in P["W2sq_between"].items()), flush=True)
        print("  update at gamma=1, relative difference: " + ", ".join(
            f"{k} {v:.3g}" for k, v in P["update_rel_diff_gamma1"].items()),
            flush=True)
        rc.write_json(os.path.join(a.out, "summary.json"), out)   # partial
        del X1, X2, Z
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    lap_pool.shutdown()
    out["finished_utc"] = rc.utcnow()
    out["wallclock_s"] = time.time() - t_start
    rc.write_json(os.path.join(a.out, "summary.json"), out)
    np.savez_compressed(os.path.join(a.out, "diffs.npz"),
                        gammas=np.array(gammas), **npz)
    print(f"\ndone in {out['wallclock_s']:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
