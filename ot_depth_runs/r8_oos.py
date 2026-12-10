#!/usr/bin/env python3
"""R8 out-of-sample evaluation (review/r8/PLAN.md, Section 6, S2 and P1).

For every arm, the cell locked on the selection pool by run_screen_r8.py is
re-evaluated, unchanged, on the disjoint confirmation pool (40 batches):
  * the constrained loss-only cell (always, if the arm had one with dL < 0;
    otherwise the arm's gate is 0 and its per-batch differences are exactly 0);
  * the J-retained cell, if any, with the paper's confirmation rule
    (confirmed iff the 95% CI upper bound < 0 and the cell is feasible).
Paired between-arm differences use the same 40 batches (10,000 resamples).

Outputs in --out: oos.json, oos_per_batch.npz, run_meta.json.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

import otdepth as od
import r8_constructions as r8
from run_screen_r8 import _jsonable, env_info, file_sha, git_head, utcnow

PRIMARY_CONTRASTS = [("barycenter", "otdus_released"),
                     ("copy_next", "otdus_released"),
                     ("otdus_aligned", "otdus_released")]


def verdict(ci, mean, delta):
    """PLAN.md Section 7: A better than B iff CI of (d_A - d_B) < 0 and
    |mean| >= delta; worse iff CI > 0 and |mean| >= delta."""
    if ci[1] < 0 and abs(mean) >= delta:
        return "first better"
    if ci[0] > 0 and abs(mean) >= delta:
        return "first worse"
    return "no material difference"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--pool-tag", required=True)
    ap.add_argument("--n-batches", type=int, default=40)
    ap.add_argument("--batch-seqs", type=int, default=od.BATCH_SEQS)
    ap.add_argument("--seq-len", type=int, default=od.SEQ_LEN)
    ap.add_argument("--screen-dirs", required=True,
                    help="comma list of run_screen_r8 output dirs (arms are "
                         "found as <dir>/<arm>/summary.json)")
    ap.add_argument("--arms", default=",".join(r8.ARMS))
    ap.add_argument("--extra-gammas", default="1.0")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--kl-probe-batches", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--plan", default="review/r8/PLAN.md")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def find_summary(screen_dirs, arm):
    hits = [os.path.join(d, arm, "summary.json") for d in screen_dirs
            if os.path.exists(os.path.join(d, arm, "summary.json"))]
    if len(hits) != 1:
        sys.exit(f"arm {arm}: expected exactly one summary.json, found {hits}")
    return hits[0]


def main():
    a = parse_args()
    t0 = time.time()
    started = utcnow()
    os.makedirs(a.out, exist_ok=True)
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    screen_dirs = [s.strip() for s in a.screen_dirs.split(",") if s.strip()]
    extra = [float(x) for x in a.extra_gammas.split(",") if x.strip()]
    cfg = od._paper_gate_config()

    model, tok = od.load_model(a.model_key, a.revision, a.dtype, a.device)
    pool = od.pack_pool(a.pool, tok, a.n_batches, a.batch_seqs, a.seq_len)
    base, probes = od.base_pass(model, pool, a.device, a.kl_probe_batches)
    L0 = float(base.mean())
    pool_sha = od.sha256_file(a.pool)
    print(f"OOS pool {a.pool} ({a.pool_tag}) sha256={pool_sha[:16]} "
          f"L0={L0:.6f} batches={tuple(pool.shape)}", flush=True)

    out = dict(pool=a.pool, pool_tag=a.pool_tag, pool_sha256=pool_sha,
               n_batches=a.n_batches, L0_conf=L0, base_losses=base.tolist(),
               boot=a.boot, delta=cfg.delta, arms={}, pairs=[])
    per_batch = {}
    for arm in arms:
        spath = find_summary(screen_dirs, arm)
        S = json.load(open(spath))
        if S.get("revision") != a.revision:
            sys.exit(f"{arm}: screened at revision {S.get('revision')}, "
                     f"evaluating {a.revision}")
        entry = dict(summary=spath, selection_pool=S["pool"],
                     selection_pool_sha256=S["pool_sha256"])
        if S["pool_sha256"] == pool_sha:
            sys.exit(f"{arm}: confirmation pool equals its selection pool")
        for tag, sel in (("lossonly", S.get("loss_only")),
                         ("J", S.get("J_selection"))):
            if sel is None:
                if tag == "lossonly":
                    entry[tag] = dict(gamma=0.0, i=None, note="no constrained "
                                      "cell with dL < 0 on the selection pool;"
                                      " the gate stays at 0")
                    per_batch[f"{arm}|{tag}"] = np.zeros(a.n_batches)
                continue
            lk = S["locked"][tag]
            if od.sha256_file(lk["path"]) != lk["file_sha256"]:
                sys.exit(f"{arm}/{tag}: locked file hash mismatch")
            meta, cand = od.load_locked(lk["path"], model)
            if r8.state_hash(cand) != lk["state_sha256"]:
                sys.exit(f"{arm}/{tag}: locked state hash mismatch")
            i, g = int(meta["i"]), float(meta["gamma"])
            assert i == lk["i"] and g == lk["gamma"]
            gammas = sorted(set([0.0, g] + extra))
            rec, diffs = od.eval_candidate(model, pool, base, probes, i, cand,
                                           gammas, a.device,
                                           a.kl_probe_batches)
            del cand
            if a.device.startswith("cuda"):
                torch.cuda.empty_cache()
            d = diffs[gammas.index(g)]
            ci = od.boot_ci(d, a.boot, seed=7)
            t, p = od.one_sided_t(d)
            r = rec[f"{g}"]
            g_J, dL_J = od.select_gamma({"0.0": rec["0.0"], f"{g}": r})
            e = dict(i=i, gamma=g, dL_sel=sel["dL_sel"], dL_conf=float(d.mean()),
                     rel_conf=float(d.mean()) / L0, ci=ci, t=t, p_one_sided=p,
                     KL=r["KL"], rep=r["rep"], Ceff=r["Ceff"],
                     feasible=r["feasible"], J_retains_on_conf=bool(g_J > 0),
                     records=rec)
            for gx in extra:
                if gx != g:
                    dx = diffs[gammas.index(gx)]
                    e[f"dL_conf_g{gx}"] = float(dx.mean())
                    e[f"ci_conf_g{gx}"] = od.boot_ci(dx, a.boot, seed=8)
            if tag == "J":
                e["confirmed"] = bool(ci[1] < 0 and r["feasible"])
            entry[tag] = e
            per_batch[f"{arm}|{tag}"] = d
            print(f"  {arm:15s} {tag:8s} i={i} g={g}: dL_conf={d.mean():+.4e} "
                  f"({100*d.mean()/L0:+.3f}%) CI=[{ci[0]:+.3e},{ci[1]:+.3e}] "
                  f"KL={r['KL']:.2e} feasible={r['feasible']}"
                  + (f" CONFIRMED={e['confirmed']}" if tag == "J" else ""),
                  flush=True)
        out["arms"][arm] = entry

    # ---- paired between-arm differences (loss-only cells) -------------------
    for k, (A, B) in enumerate(itertools.combinations(arms, 2)):
        if (B, A) in PRIMARY_CONTRASTS:
            A, B = B, A
        dA, dB = per_batch[f"{A}|lossonly"], per_batch[f"{B}|lossonly"]
        diff = dA - dB
        ci = od.boot_ci(diff, a.boot, seed=100 + k)
        m = float(diff.mean())
        out["pairs"].append(dict(first=A, second=B, mean=m, rel=m / L0, ci=ci,
                                 primary=(A, B) in PRIMARY_CONTRASTS,
                                 verdict=verdict(ci, m, cfg.delta)))
        print(f"  pair {A} - {B}: {m:+.4e} CI=[{ci[0]:+.3e},{ci[1]:+.3e}] "
              f"-> {verdict(ci, m, cfg.delta)}", flush=True)

    json.dump(out, open(os.path.join(a.out, "oos.json"), "w"), indent=1,
              default=_jsonable)
    np.savez_compressed(os.path.join(a.out, "oos_per_batch.npz"),
                        base=base, **{k.replace("|", "__"): v
                                      for k, v in per_batch.items()})
    meta = dict(argv=sys.argv, started_utc=started, finished_utc=utcnow(),
                wallclock_s=time.time() - t0, env=env_info(a.device),
                git_head=git_head(), plan=a.plan, plan_sha256=file_sha(a.plan),
                otdepth_sha256=file_sha(od.__file__),
                r8_constructions_sha256=file_sha(r8.__file__),
                oos_sha256=file_sha(__file__))
    json.dump(meta, open(os.path.join(a.out, "run_meta.json"), "w"), indent=1,
              default=_jsonable)
    print(f"done in {meta['wallclock_s']:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
