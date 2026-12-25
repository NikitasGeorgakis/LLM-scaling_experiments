#!/usr/bin/env python3
"""R9c: KL and representation drift on every batch, not only the first
(review/r9/PLAN.md, item 3; external review of 14 Dec 2026, pp. 2 and 9).

The screens and R1b estimate KL and D_rep on the first batch only
(kl_probe_batches = 1). This script re-evaluates one candidate on a pool and
records, for every batch and every requested gate, the paired loss change,
KL(p_base || p_gamma) and D_rep, with the same definitions as
otdepth.eval_candidate (KL averaged over all positions of the batch; D_rep the
ratio of summed squared norms over the batch). It then recomputes J with
all-batch KL and D_rep and gives bootstrap intervals (batches resampled
jointly) for J, for the shortfall (P + c)/r and for the break-even multiplier
of the efficiency weight.

Default use (R1b): copy_next at position 34 of GPT-2 Large, gamma = 0.1, on
pool C, 40 batches; the per-batch losses are checked against R1b's final.json.
Optional: the same cell on the R1 selection pools at every gate of R1, checked
against R1's screen.npz.

usage (from ot_depth_runs/):
  python3 r9_r1b_kl.py --pool pools/C_final.jsonl --n-batches 40 \
      --gammas 0.1 --ref-final runs/r1b_final/final.json --tag C_r1b \
      --out runs/r9/r1b_kl
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import otdepth as od
import r9_common as rc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
from ceff import of as ceff_of  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", default="gpt2-large")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--construction", default="copy_next")
    ap.add_argument("--position", type=int, default=34)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-batches", type=int, default=40)
    ap.add_argument("--batch-seqs", type=int, default=od.BATCH_SEQS)
    ap.add_argument("--seq-len", type=int, default=od.SEQ_LEN)
    ap.add_argument("--gammas", default="0.1",
                    help="comma list, or 'r1' for R1's screen and refinement gates")
    ap.add_argument("--ceff", type=float, default=None,
                    help="C_eff of the candidate as run (default: from --ref-summary,"
                         " else measured)")
    ap.add_argument("--ref-final", default=None, help="R1b runs/r1b_final/final.json")
    ap.add_argument("--ref-summary", default=None,
                    help="R1 summary.json of the same pool (records, refine_records)")
    ap.add_argument("--ref-npz", default=None, help="R1 screen.npz of the same pool")
    ap.add_argument("--locked", default=None,
                    help="optional locked candidate (.pt) to compare with the rebuilt one")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


@torch.no_grad()
def per_batch(model, pool, i, cand, gammas, device):
    """For every batch: base loss, then for each gamma the loss, KL and drift."""
    nb = pool.shape[0]
    G = len(gammas)
    base = np.zeros(nb)
    loss = np.zeros((G, nb))
    kl = np.zeros((G, nb))
    rep = np.zeros((G, nb))
    for b in range(nb):
        l0, logits = od.batch_nll(model, pool[b], device)
        base[b] = l0
        logp0 = F.log_softmax(logits, dim=-1)
        del logits
        with od.inserted(model, i, cand, 0.0) as gate:
            for k, g in enumerate(gammas):
                gate.gamma = float(g)
                gate.reset_probe()
                gate.record = True
                lg, logits = od.batch_nll(model, pool[b], device)
                gate.record = False
                loss[k, b] = lg
                kl[k, b] = od.kl_vs_base(logits, logp0)
                rep[k, b] = gate.drift_num / max(gate.drift_den, 1e-12)
                del logits
        del logp0
    return base, loss, kl, rep


def main():
    a = parse_args()
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    cfg = od._paper_gate_config()

    ref_s = json.load(open(a.ref_summary)) if a.ref_summary else None
    if a.gammas == "r1":
        if ref_s is None:
            raise SystemExit("--gammas r1 needs --ref-summary")
        gs = {float(g) for g in ref_s["records"][str(a.position)]}
        gs |= {float(g) for g in (ref_s.get("refine_records") or {})}
        gammas = sorted(g for g in gs if g > 0)
    else:
        gammas = [float(x) for x in a.gammas.split(",")]

    model, tok = od.load_model(a.model_key, a.revision, a.dtype, a.device)
    pool = od.pack_pool(a.pool, tok, a.n_batches, a.batch_seqs, a.seq_len)
    cand = od.build_candidate(model, a.position, a.construction)
    h = rc.state_hash(cand)
    locked = None
    if a.locked and os.path.exists(a.locked):
        meta, lc = od.load_locked(a.locked, model)
        locked = {"path": a.locked, "file_sha256": rc.file_sha(a.locked),
                  "gamma": meta.get("gamma"), "i": meta.get("i"),
                  "state_identical": rc.state_hash(lc) == h}
        del lc

    ceff, ceff_src = a.ceff, "argument"
    if ceff is None:
        ceff, ceff_src = ceff_of(a.model_key), "results/ceff.csv"
    if ceff is None and ref_s is not None:
        for g, r in ref_s["records"][str(a.position)].items():
            if float(g) > 0:
                ceff, ceff_src = float(r["Ceff"]), a.ref_summary
                break
    if ceff is None:
        with od.inserted(model, a.position, cand, 0.0) as gate:
            ceff = float(od._efficiency_cost(model, cand, gate, pool, a.device))
        ceff_src = "measured"

    t0 = time.time()
    base, loss, kl, rep = per_batch(model, pool, a.position, cand, gammas,
                                    a.device)
    d = loss - base[None, :]
    L0b = base
    L0 = float(base.mean())
    print(f"{a.tag}: {a.model_key} {a.construction}@{a.position} pool={a.pool} "
          f"L0={L0:.6f} batches={pool.shape[0]} gammas={gammas} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ---- checks against the stored runs -------------------------------------
    checks = {}
    if a.ref_final:
        F_ = json.load(open(a.ref_final))
        rb = np.array(F_["base_losses"], float)
        checks["final_base_losses_max_abs"] = float(np.abs(rb - base).max())
        pc = F_["per_candidate_losses"]
        cl = np.array(pc[a.construction] if isinstance(pc, dict) else pc[0], float)
        rr = [r for r in F_["results"] if r.get("candidate") == a.construction]
        g_ref = float(rr[0]["gamma"]) if rr else None
        if g_ref in gammas:
            k = gammas.index(g_ref)
            # run_final_pool.py stores base + d with d = loss - base
            checks["final_candidate_losses_max_abs"] = float(
                np.abs(cl - (rb + (loss[k] - base))).max())
            checks["final_KL_first_batch"] = {"stored": rr[0]["KL"],
                                              "this_run": float(kl[k, 0])}
            checks["final_rep_first_batch"] = {"stored": rr[0]["rep"],
                                               "this_run": float(rep[k, 0])}
    if a.ref_npz:
        z = np.load(a.ref_npz, allow_pickle=True)
        zp = [int(p) for p in z["positions"]]
        zg = [float(g) for g in z["gammas"]]
        if a.position in zp:
            pi = zp.index(a.position)
            mx = {f"{g}": float(np.abs(z["diffs"][pi, zg.index(g)] - d[k]).max())
                  for k, g in enumerate(gammas) if g in zg}
            checks["screen_per_batch_max_abs"] = mx
    if ref_s is not None:
        recs = dict(ref_s["records"][str(a.position)])
        recs.update(ref_s.get("refine_records") or {})
        cmp = {}
        for k, g in enumerate(gammas):
            r = recs.get(f"{g}")
            if r is not None and float(g) > 0:
                cmp[f"{g}"] = {"dL_stored": r["dL_raw"], "dL_this": float(d[k].mean()),
                               "KL_stored_1batch": r["KL"], "KL_this_batch0": float(kl[k, 0]),
                               "rep_stored_1batch": r["rep"],
                               "rep_this_batch0": float(rep[k, 0])}
        checks["summary_records"] = cmp
    for key, v in checks.items():
        print(f"  check {key}: {v}", flush=True)

    # ---- J with first-batch and all-batch KL / D_rep -------------------------
    c = cfg.lam_eff * ceff / cfg.eps_eff
    rows = {}
    for k, g in enumerate(gammas):
        def terms(dm, L0m, klm, repm):
            r = -cfg.lam_L * dm / (abs(L0m) + cfg.eps_L)
            Pt = (cfg.lam_KL * klm / cfg.eps_KL + cfg.lam_rep * repm / cfg.eps_rep
                  + cfg.lam_gamma * g * g)
            return r, Pt
        r_all, P_all = terms(d[k].mean(), L0, kl[k].mean(), rep[k].mean())
        r_1, P_1 = terms(d[k].mean(), L0, kl[k, 0], rep[k, 0])
        # bootstrap over batches, all four quantities resampled together
        rng = np.random.default_rng(1000 + k)
        idx = rng.integers(0, len(base), size=(a.boot, len(base)))
        db, Lb = d[k][idx].mean(1), L0b[idx].mean(1)
        kb, rb_ = kl[k][idx].mean(1), rep[k][idx].mean(1)
        rB, PB = terms(db, Lb, kb, rb_)
        JB = PB + c - rB
        with np.errstate(divide="ignore", invalid="ignore"):
            shortB = np.where(rB > 0, (PB + c) / rB, np.inf)
            mB = (rB - PB) / c
        q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        rows[f"{g}"] = {
            "gamma": g, "dL": float(d[k].mean()), "dL_rel": float(d[k].mean() / L0),
            "dL_se": float(d[k].std(ddof=1) / np.sqrt(len(base))),
            "KL_mean": float(kl[k].mean()), "KL_sd": float(kl[k].std(ddof=1)),
            "KL_first_batch": float(kl[k, 0]),
            "rep_mean": float(rep[k].mean()), "rep_sd": float(rep[k].std(ddof=1)),
            "rep_first_batch": float(rep[k, 0]),
            "r": r_all, "P_all_batches": P_all, "P_first_batch": P_1, "c": c,
            "J_all_batches": P_all + c - r_all, "J_first_batch": P_1 + c - r_1,
            "J_ci": q(JB), "P_ci": q(PB),
            "shortfall": (P_all + c) / r_all if r_all > 0 else None,
            "shortfall_ci": q(shortB),
            "m_star": (r_all - P_all) / c, "m_star_ci": q(mB),
            "P_J_positive": float((JB > 0).mean())}
        R = rows[f"{g}"]
        print(f"  gamma={g:<6g} dL/L0={100 * R['dL_rel']:+.3f}%  KL: batch0 "
              f"{R['KL_first_batch']:.3e}, all {R['KL_mean']:.3e}  rep: batch0 "
              f"{R['rep_first_batch']:.3e}, all {R['rep_mean']:.3e}  J: "
              f"{R['J_first_batch']:+.5f} -> {R['J_all_batches']:+.5f} "
              f"[{R['J_ci'][0]:+.5f}, {R['J_ci'][1]:+.5f}]  m*={R['m_star']:.3f} "
              f"[{R['m_star_ci'][0]:.3f}, {R['m_star_ci'][1]:.3f}]", flush=True)

    out = {"script": "r9_r1b_kl.py", "tag": a.tag, "args": vars(a),
           "env": rc.env_info(a.device), "git_head": rc.git_head(),
           "model": od.MODELS.get(a.model_key, a.model_key),
           "construction": a.construction, "position": a.position,
           "pool_sha256": rc.file_sha(a.pool), "n_batches": int(pool.shape[0]),
           "candidate_state_sha256": h, "locked": locked,
           "Ceff": ceff, "Ceff_source": ceff_src, "L0": L0, "gammas": gammas,
           "checks": checks, "rows": rows, "wallclock_s": time.time() - t_start}
    rc.write_json(os.path.join(a.out, f"{a.tag}.json"), out)
    np.savez_compressed(os.path.join(a.out, f"{a.tag}_per_batch.npz"),
                        gammas=np.array(gammas), base=base, loss=loss, kl=kl,
                        rep=rep)
    print(f"done in {out['wallclock_s']:.0f} s -> {a.out}/{a.tag}.json", flush=True)


if __name__ == "__main__":
    main()
