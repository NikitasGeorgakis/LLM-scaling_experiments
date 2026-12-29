#!/usr/bin/env python3
"""R14 out-of-sample evaluation (review/r14/PLAN.md).

The cells of one job of r14_cells.json (the best cell of every construction on
every screen of the comparison, chosen on the selection pools by
review/r14/table_r14.py) are rebuilt and evaluated, unchanged, on a disjoint
confirmation pool: 40 batches of 8x1024 tokens, the paired per-batch loss
change against the base model, its mean, a 95% bootstrap interval and a
one-sided t-test. On the same batches, for every two constructions of the same
screen, the paired difference, its interval and the verdict of R8's rule
(first better iff the interval is below 0 and |mean| >= delta).

A rebuilt block whose state hash differs from the one recorded by its screen
is evaluated, flagged and excluded by the analysis (hash_match false).

    python3 oos_r14.py --model-key gpt2-large --revision <commit> \
        --pool pools/C_final.jsonl --pool-tag C --cells r14_cells.json \
        --job gpt2-large_C --out runs/r14/gpt2-large_C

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
import r10_constructions as r10
from run_screen_r8 import _jsonable, env_info, file_sha, git_head, utcnow

OTDUS = ("otdus_released", "otdus_aligned")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--pool-tag", required=True)
    ap.add_argument("--n-batches", type=int, default=40)
    ap.add_argument("--batch-seqs", type=int, default=od.BATCH_SEQS)
    ap.add_argument("--seq-len", type=int, default=od.SEQ_LEN)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--bary-eta", type=float, default=0.05)
    ap.add_argument("--bary-rounds", type=int, default=25)
    ap.add_argument("--bary-iters", type=int, default=80)
    ap.add_argument("--cost-norm", default="mean", choices=["mean", "none"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--kl-probe-batches", type=int, default=1)
    ap.add_argument("--allow-selection-pool", action="store_true",
                    help="tests only: evaluate on the selection pool itself")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--plan", default="review/r14/PLAN.md")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def verdict(ci, mean, delta):
    if ci[1] < 0 and abs(mean) >= delta:
        return "first better"
    if ci[0] > 0 and abs(mean) >= delta:
        return "first worse"
    return "no material difference"


def main():
    a = parse_args()
    t0 = time.time()
    started = utcnow()
    C = json.load(open(a.cells))
    if a.job not in C["jobs"]:
        sys.exit(f"job {a.job} not in {a.cells}")
    J = C["jobs"][a.job]
    for k, v in (("model_key", a.model_key), ("revision", a.revision),
                 ("pool", a.pool), ("pool_tag", a.pool_tag)):
        if J[k] != v:
            sys.exit(f"{a.cells}: job {a.job} has {k} {J[k]!r}, not {v!r}")
    os.makedirs(a.out, exist_ok=True)
    cfg = od._paper_gate_config()
    bary = dict(eta=a.bary_eta, rounds=a.bary_rounds,
                sinkhorn_iters=a.bary_iters, cost_norm=a.cost_norm)

    model, tok = od.load_model(a.model_key, a.revision, a.dtype, a.device)
    n_blocks = len(od.get_blocks(model))
    pool = od.pack_pool(a.pool, tok, a.n_batches, a.batch_seqs, a.seq_len)
    base, probes = od.base_pass(model, pool, a.device, a.kl_probe_batches)
    L0 = float(base.mean())
    pool_sha = od.sha256_file(a.pool)
    print(f"{a.model_key}@{a.revision} blocks={n_blocks} confirmation pool "
          f"{a.pool} ({a.pool_tag}) sha256={pool_sha[:16]} L0={L0:.6f} "
          f"batches={tuple(pool.shape)}", flush=True)
    L0_check = None
    if J.get("L0_conf_expected") is not None:            # V2
        L0_check = dict(expected=J["L0_conf_expected"], diff=L0 - J["L0_conf_expected"])
        print(f"L0 - stored L0 = {L0_check['diff']:+.3e} (tolerance 1e-05)", flush=True)
        if abs(L0_check["diff"]) > 1e-5:
            sys.exit("L0 differs from the stored one: not the same model, pool or batches")
    b10 = r10.R10Builder(model, a.tau, bary, a.device, verbose=False)
    b8 = r8.R8Builder(model, a.tau, bary, a.device, verbose=False)

    out = dict(job=a.job, model=a.model_key, revision=a.revision, pool=a.pool,
               pool_tag=a.pool_tag, pool_sha256=pool_sha, n_batches=a.n_batches,
               L0_conf=L0, L0_check=L0_check, base_losses=base.tolist(), boot=a.boot,
               delta=cfg.delta, cells=[], pairs=[])
    per_batch = {}
    for k, c in enumerate(J["cells"]):
        key = f"{c['screen']}|{c['arm']}"
        if c["selection_pool_sha256"] == pool_sha and not a.allow_selection_pool:
            sys.exit(f"{key}: the confirmation pool is its selection pool")
        i, g = int(c["i"]), float(c["gamma"])
        if not 0 <= i < n_blocks - 1 or not 0 < g <= 1:
            sys.exit(f"{key}: bad cell ({i}, {g})")
        t1 = time.time()
        builder = b8 if c["arm"] in OTDUS else b10
        cand = builder.build(i, c["arm"])
        h = r8.state_hash(cand)
        match = None if not c.get("cand_sha256") else h == c["cand_sha256"]
        rec, diffs = od.eval_candidate(model, pool, base, probes, i, cand,
                                       [0.0, g], a.device, a.kl_probe_batches)
        del cand
        b10.reset()
        b8.reset()
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        d = diffs[1]
        ci = od.boot_ci(d, a.boot, seed=7 + k)
        t, p = od.one_sided_t(d)
        r = rec[f"{g}"]
        e = dict(screen=c["screen"], arm=c["arm"], i=i, gamma=g,
                 selection_pool=c.get("selection_pool"),
                 selection_pool_sha256=c["selection_pool_sha256"],
                 dL_sel=c.get("dL_sel"), rel_sel=c.get("rel_sel"),
                 dL_conf=float(d.mean()), rel_conf=float(d.mean()) / L0, ci=ci,
                 t=t, p_one_sided=p, KL=r["KL"], rep=r["rep"],
                 within_tolerances=bool(r["KL"] <= 0.05 and r["rep"] <= 0.05),
                 cand_sha256=h, cand_sha256_screen=c.get("cand_sha256"),
                 hash_match=match, build_eval_s=time.time() - t1)
        out["cells"].append(e)
        per_batch[key] = d
        print(f"  {c['screen']:18s} {c['arm']:15s} ({i}, {g:g}): in sample "
              f"{100 * (c.get('rel_sel') or 0):+.4f}%, confirmation "
              f"{100 * d.mean() / L0:+.4f}% CI [{100 * ci[0] / L0:+.4f}, "
              f"{100 * ci[1] / L0:+.4f}]% p={p:.3g} KL={r['KL']:.2e} "
              f"hash {'=' if match else ('?' if match is None else 'DIFFERS')}",
              flush=True)

    # ---- paired differences between the constructions of each screen --------
    screens = sorted({c["screen"] for c in J["cells"]})
    n = 0
    for s in screens:
        arms = [c["arm"] for c in J["cells"] if c["screen"] == s]
        for A, B in itertools.combinations(arms, 2):
            diff = per_batch[f"{s}|{A}"] - per_batch[f"{s}|{B}"]
            ci = od.boot_ci(diff, a.boot, seed=100 + n)
            m = float(diff.mean())
            n += 1
            out["pairs"].append(dict(screen=s, first=A, second=B, mean=m,
                                     rel=m / L0, ci=ci,
                                     verdict=verdict(ci, m, cfg.delta)))
            print(f"  {s:18s} {A} - {B}: {100 * m / L0:+.4f}% CI "
                  f"[{100 * ci[0] / L0:+.4f}, {100 * ci[1] / L0:+.4f}]% -> "
                  f"{verdict(ci, m, cfg.delta)}", flush=True)

    json.dump(out, open(os.path.join(a.out, "oos.json"), "w"), indent=1,
              default=_jsonable)
    np.savez_compressed(os.path.join(a.out, "oos_per_batch.npz"), base=base,
                        **{k.replace("|", "__"): v for k, v in per_batch.items()})
    meta = dict(argv=sys.argv, started_utc=started, finished_utc=utcnow(),
                wallclock_s=time.time() - t0, env=env_info(a.device),
                git_head=git_head(), plan=a.plan, plan_sha256=file_sha(a.plan),
                cells=a.cells, cells_sha256=file_sha(a.cells),
                otdepth_sha256=file_sha(od.__file__),
                r8_constructions_sha256=file_sha(r8.__file__),
                r10_constructions_sha256=file_sha(r10.__file__),
                oos_sha256=file_sha(__file__))
    json.dump(meta, open(os.path.join(a.out, "run_meta.json"), "w"), indent=1,
              default=_jsonable)
    print(f"done in {meta['wallclock_s']:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
