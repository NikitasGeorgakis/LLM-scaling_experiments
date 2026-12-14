#!/usr/bin/env python3
"""R9b: the OT-DUS arms of R8 with a numerically stable Sinkhorn, and a
'half of the next block' arm (review/r9/PLAN.md, item 2; external review of
14 Dec 2026, p. 7). Exploratory; R8's plan, code and results are unchanged.

Llama-3.2-1B at the revision pinned by R8, on R8's selection pool (L_sel).

  (a) reproduction: otdus_released rebuilt at --repro-position with R8's
      code; state hash against R8's summary, per-batch loss changes on the
      full grid against R8's screen.npz.
  (b) stable plans: every OT-DUS plan recomputed with POT's log-domain
      Sinkhorn (method='sinkhorn_log') in float64 (same cost, regularisation
      and iteration limit as the released code). At --stable-eval-positions
      the two OT-DUS arms are evaluated on the full grid with these plans;
      at --stable-diag-positions only the plans and the fused weights are
      compared with R8's.
  (c) half_next: the otdus_released block of R8 (same plans, hence the same
      input and post-attention norms) with each of its seven projections
      replaced by one half of the next block's. Evaluated on the full grid at
      --half-positions and compared batch by batch with R8's otdus_released.

usage (from ot_depth_runs/, after `source r8_env.sh`):
  python3 r9_r8pos6.py --model-key "$R8_MODEL" --revision "$R8_REV" \
      --pool pools_r8/L_sel.jsonl --r8-dir runs/r8/fwe_sel_otdus \
      --out runs/r9/r8pos6
"""
import argparse
import contextlib
import json
import os
import time
import warnings

import numpy as np
import torch

import otdepth as od
import r8_constructions as r8
import r9_common as rc

PROJ = ("self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
NORMS = ("input_layernorm.weight", "post_attention_layernorm.weight")


def compute_ot_mapping_stable(W1, W2, reg=r8.OTDUS_REG,
                              numItermax=r8.OTDUS_NUM_ITER_MAX):
    """compute_ot_mapping with the same cost (Euclidean, torch.cdist p=2),
    uniform marginals, regularisation and iteration limit, solved in float64
    in the log domain. Returns a float32 plan, as the fusion expects."""
    import ot
    M = torch.cdist(W1.double(), W2.double(), p=2)
    a = torch.ones(W1.shape[0], dtype=M.dtype, device=M.device) / W1.shape[0]
    b = torch.ones(W2.shape[0], dtype=M.dtype, device=M.device) / W2.shape[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        T, log = ot.sinkhorn(a, b, M, reg, method="sinkhorn_log",
                             numItermax=numItermax, stopThr=1e-9, log=True)
    diag = r8._plan_diagnostics(T, M, reg, log, caught)
    diag["solver"] = "sinkhorn_log float64"
    del M
    return T.float(), diag


@contextlib.contextmanager
def stable_plans():
    """Route r8_constructions.otdus_fuse through the stable solver."""
    orig = r8.compute_ot_mapping
    r8.compute_ot_mapping = compute_ot_mapping_stable
    try:
        yield
    finally:
        r8.compute_ot_mapping = orig


def build_half_next(builder, model, i):
    """otdus_released of R8 at position i, with every projection set to one
    half of the next block's (norms untouched)."""
    cand = builder.build(i, "otdus_released")
    ref_norms = {k: cand.state_dict()[k].clone() for k in NORMS}
    nxt = od.get_blocks(model)[i + 1].state_dict()
    sd = cand.state_dict()
    with torch.no_grad():
        for k in PROJ:
            sd[k].copy_(0.5 * nxt[k].to(sd[k].device, sd[k].dtype))
    same_norms = all(torch.equal(cand.state_dict()[k], ref_norms[k])
                     for k in NORMS)
    return cand, same_norms


def weight_changes(a, b):
    """||a_k - b_k|| / ||b_k|| per tensor of two candidates."""
    sa, sb = a.state_dict(), b.state_dict()
    return {k: rc.rel_diff(sa[k].float(), sb[k].float()) for k in sb}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-batches", type=int, default=25)
    ap.add_argument("--batch-seqs", type=int, default=od.BATCH_SEQS)
    ap.add_argument("--seq-len", type=int, default=od.SEQ_LEN)
    ap.add_argument("--r8-dir", required=True,
                    help="R8 screen directory with otdus_released/ "
                         "(runs/r8/fwe_sel_otdus)")
    ap.add_argument("--repro-position", type=int, default=6)
    ap.add_argument("--stable-eval-positions", default="6")
    ap.add_argument("--stable-diag-positions", default="0,5,6,14")
    ap.add_argument("--half-positions", default="all")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main():
    a = parse_args()
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    grid = od.FULL_GRID
    model, tok = od.load_model(a.model_key, a.revision, a.dtype, a.device)
    if od.arch_of(model) != "llama":
        raise SystemExit("R9b is for the Llama model of R8")
    n_blocks = len(od.get_blocks(model))
    pool = od.pack_pool(a.pool, tok, a.n_batches, a.batch_seqs, a.seq_len)
    base_losses, probes = od.base_pass(model, pool, a.device, 1)
    L0 = float(base_losses.mean())

    rdir = os.path.join(a.r8_dir, "otdus_released")
    R8s = json.load(open(os.path.join(rdir, "summary.json")))
    R8z = np.load(os.path.join(rdir, "screen.npz"), allow_pickle=True)
    r8_pos = [int(p) for p in R8z["positions"]]
    r8_gam = [float(g) for g in R8z["gammas"]]
    assert r8_gam == [float(g) for g in grid], "R8 grid differs from FULL_GRID"
    print(f"{a.model_key}@{a.revision} blocks={n_blocks} L0={L0!r} "
          f"(R8: {R8s['L0_sel']!r}, equal={L0 == R8s['L0_sel']}) "
          f"pool sha256={rc.file_sha(a.pool)[:16]} (R8: "
          f"{R8s['pool_sha256'][:16]})", flush=True)

    out = {"script": "r9_r8pos6.py", "args": vars(a), "started_utc": rc.utcnow(),
           "env": rc.env_info(a.device), "git_head": rc.git_head(),
           "L0": L0, "L0_r8": R8s["L0_sel"], "pool_sha256": rc.file_sha(a.pool),
           "pool_sha256_r8": R8s["pool_sha256"], "grid": grid,
           "r8_summary_sha256": rc.file_sha(os.path.join(rdir, "summary.json")),
           "r8_screen_sha256": rc.file_sha(os.path.join(rdir, "screen.npz"))}
    npz = {}

    def evaluate(cand, i, tag):
        t0 = time.time()
        rec, diffs = od.eval_candidate(model, pool, base_losses, probes, i,
                                       cand, grid, a.device, 1)
        g_star, dL = od.select_gamma(rec)
        npz[f"{tag}_p{i}"] = diffs
        r1 = rec[f"{grid[-1]}"]
        print(f"  {tag:24s} pos {i:>2}: gamma*={g_star:<6g} "
              f"dL(0.03)={rec['0.03']['dL_raw']:+.3e} "
              f"dL(1)={r1['dL_raw']:+.3e} KL(1)={r1['KL']:.2e} "
              f"rep(1)={r1['rep']:.2e} ({time.time() - t0:.0f}s)", flush=True)
        return {"records": rec, "gamma_star": g_star, "dL_at_gamma_star": dL}, diffs

    def paired_vs_r8(diffs, i):
        pi = r8_pos.index(i)
        return {f"{g}": rc.paired_summary(diffs[k], R8z["diffs"][pi, k], a.boot,
                                          seed=2000 + i)
                for k, g in enumerate(grid) if g > 0}

    # ---- (a) reproduction of R8's otdus_released --------------------------
    builder = r8.R8Builder(model, 0.5, None, a.device, verbose=False)
    i = a.repro_position
    cand = builder.build(i, "otdus_released")
    h = rc.state_hash(cand)
    res, diffs = evaluate(cand, i, "otdus_released_rebuilt")
    pi = r8_pos.index(i)
    out["reproduction"] = {
        "position": i, "state_sha256": h,
        "state_sha256_r8": R8s["cand_sha256"][str(i)],
        "state_identical": h == R8s["cand_sha256"][str(i)],
        "max_abs_diff_per_batch": float(np.abs(diffs - R8z["diffs"][pi]).max()),
        "result": res}
    print(f"(a) rebuilt otdus_released at {i}: state identical "
          f"{out['reproduction']['state_identical']}; max |per-batch "
          f"difference| vs R8 {out['reproduction']['max_abs_diff_per_batch']:.3g}",
          flush=True)
    asrun_cands = {i: cand}

    # ---- (b) stable plans ---------------------------------------------------
    diag_pos = [int(x) for x in a.stable_diag_positions.split(",") if x]
    eval_pos = [int(x) for x in a.stable_eval_positions.split(",") if x]
    out["stable"] = {}
    for i in sorted(set(diag_pos) | set(eval_pos)):
        builder.reset()
        rel = (asrun_cands[i] if i in asrun_cands
               else builder.build(i, "otdus_released"))
        asrun = {"released": rel, "aligned": builder.build(i, "otdus_aligned")}
        asrun_diag = builder.diag.get(str(i), {}).get("plans", {})
        sb = r8.R8Builder(model, 0.5, None, a.device, verbose=False)
        with stable_plans():
            t0 = time.time()
            stab = {"released": sb.build(i, "otdus_released"),
                    "aligned": sb.build(i, "otdus_aligned")}
            t_plans = time.time() - t0
        S = {"plans": sb.diag[str(i)]["plans"],
             "plans_as_run": asrun_diag,
             "fused": {v: sb.diag[str(i)][v] for v in ("released", "aligned")},
             "seconds_plans": t_plans,
             "weight_change_vs_as_run": {
                 v: weight_changes(stab[v], asrun[v]) for v in stab}}
        print(f"(b) position {i}: stable plans in {t_plans:.0f}s; " + "; ".join(
            f"{k.split('.')[-2]}|{k.split('|')[1]} niter={d['niter']} "
            f"rowdev={d['row_marginal_maxdev']:.1e} "
            f"coldev={d['col_marginal_maxdev']:.1e}"
            for k, d in S["plans"].items()), flush=True)
        if i in eval_pos:
            for v in ("released", "aligned"):
                res, diffs = evaluate(stab[v], i, f"otdus_{v}_stable")
                res["paired_vs_r8_otdus_released"] = paired_vs_r8(diffs, i)
                S[f"eval_{v}"] = res
        out["stable"][str(i)] = S
        del asrun, stab
        asrun_cands.pop(i, None)
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        rc.write_json(os.path.join(a.out, "summary.json"), out)   # partial

    # ---- (c) half of the next block -------------------------------------------
    half_pos = (list(range(n_blocks - 1)) if a.half_positions == "all"
                else [int(x) for x in a.half_positions.split(",")])
    out["half_next"] = {}
    for i in half_pos:
        builder.reset()
        released = builder.build(i, "otdus_released")
        h_rel = rc.state_hash(released)
        cand, same_norms = build_half_next(builder, model, i)
        changes = weight_changes(cand, released)
        del released
        res, diffs = evaluate(cand, i, "half_next")
        res.update({
            "norms_equal_otdus_released": same_norms,
            "otdus_released_state_identical_r8":
                h_rel == R8s["cand_sha256"][str(i)],
            "rel_change_vs_otdus_released": changes,
            "paired_vs_r8_otdus_released": paired_vs_r8(diffs, i)})
        out["half_next"][str(i)] = res
        del cand
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        rc.write_json(os.path.join(a.out, "summary.json"), out)   # partial

    # ---- summary over positions at gamma = 1 and at the best cell -------------
    rows = []
    for i in half_pos:
        pi = r8_pos.index(i)
        H = out["half_next"][str(i)]
        rows.append({"i": i,
                     "half_dL_g1_rel": H["records"]["1.0"]["dL_raw"] / L0,
                     "r8_dL_g1_rel": float(R8z["diffs"][pi, -1].mean()) / L0,
                     "diff_g1": H["paired_vs_r8_otdus_released"]["1.0"]})
    if rows:
        x = np.array([r["half_dL_g1_rel"] for r in rows])
        y = np.array([r["r8_dL_g1_rel"] for r in rows])
        out["half_next_summary"] = {
            "rows": rows,
            "mean_dL_g1_rel_half": float(x.mean()),
            "mean_dL_g1_rel_r8_released": float(y.mean()),
            "pearson_g1": float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else None,
            "max_abs_diff_g1_rel": float(np.abs(x - y).max())}
        print(f"(c) gamma=1, mean dL/L0 over {len(rows)} positions: half_next "
              f"{100 * x.mean():+.3f}%, R8 otdus_released {100 * y.mean():+.3f}%;"
              f" largest |difference| {100 * np.abs(x - y).max():.3f} points",
              flush=True)

    out["finished_utc"] = rc.utcnow()
    out["wallclock_s"] = time.time() - t_start
    rc.write_json(os.path.join(a.out, "summary.json"), out)
    np.savez_compressed(os.path.join(a.out, "diffs.npz"), grid=np.array(grid),
                        **npz)
    print(f"done in {out['wallclock_s']:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
