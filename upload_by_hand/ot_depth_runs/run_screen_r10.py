#!/usr/bin/env python3
"""R10 screen (review/r10/PLAN.md): the R8 screen for every architecture,
with the arms of r10_constructions.py (hard_ot, barycenter, naive, copy_next).
Several arms x all insertion positions x FULL_GRID on one pool, in one process
(one base pass, the same batches for every arm), then per-arm refinement and
locking.

Written from run_screen_r8.py by review/r10/make_run_screen_r10.py; the
differences are the arms, the architectures and the check of the base loss.

Selection code is otdepth's, unchanged: eval_candidate (losses, KL, D_rep,
C_eff), select_gamma (J, feasibility, materiality), boot_ci.

Per arm, in <out>/<arm>/:
  summary.json  screen rows, per-position records, refinement, J selection,
                constrained loss-only selection, locked candidates (path, sha256)
  screen.npz    diffs [n_pos, n_gamma, n_batch], feasible, sel_idx, gammas,
                positions, meta  (same layout as run_screen.py)
  screen.csv    one row per position
  refine.npz    diffs_i<pos> [n_rgamma, n_batch] and rgrid_i<pos> per refined position
  locked/<arm>_lossonly.pt, locked/<arm>_J.pt   (*.pt are never committed)
and in <out>/: run_meta.json.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

import otdepth as od
import r8_constructions as r8
import r10_constructions as r10


def _jsonable(o):
    if hasattr(o, "item"):
        try:
            return o.item()
        except (ValueError, RuntimeError):
            pass
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def env_info(device):
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "host": platform.node()}
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import ot
        info["pot"] = ot.__version__
    except Exception:
        info["pot"] = None
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    info["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
    return info


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return None


def file_sha(path):
    return od.sha256_file(path) if path and os.path.exists(path) else None


def lo_constrained_best(records):
    """Most negative mean dL over gamma > 0 cells that satisfy KL, D_rep and
    C_eff tolerances; ties -> smaller gamma. Returns (gamma, dL) or None."""
    best = None
    for r in records.values():
        g = float(r["gamma"])
        dl = float(r["dL_raw"])
        if g == 0.0 or not np.isfinite(dl):
            continue
        if (r["KL"] <= od.EPS_KL and r["rep"] <= od.EPS_REP
                and r["Ceff"] <= od.EPS_EFF):
            if best is None or (dl, g) < best:
                best = (dl, g)
    return None if best is None else (best[1], best[0])


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--arms", required=True,
                    help="comma list from " + ",".join(r10.ARMS))
    ap.add_argument("--pool", required=True)
    ap.add_argument("--pool-tag", required=True,
                    help="short name recorded in outputs, e.g. fwe_sel, pile_H")
    ap.add_argument("--n-batches", type=int, default=25)
    ap.add_argument("--batch-seqs", type=int, default=od.BATCH_SEQS)
    ap.add_argument("--seq-len", type=int, default=od.SEQ_LEN)
    ap.add_argument("--grid", default="full", choices=["full", "small"])
    ap.add_argument("--gammas", default=None,
                    help="comma list of gamma > 0, evaluated instead of --grid "
                         "(gamma = 0 is always included)")
    ap.add_argument("--positions", default="all")
    ap.add_argument("--refine-top", type=int, default=3,
                    help="refine at this many top loss-only positions per arm "
                         "(0 disables refinement)")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--boot-select", type=int, default=2000)
    ap.add_argument("--kl-probe-batches", type=int, default=1)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--bary-eta", type=float, default=0.05)
    ap.add_argument("--bary-rounds", type=int, default=25)
    ap.add_argument("--bary-iters", type=int, default=80)
    ap.add_argument("--cost-norm", default="mean", choices=["mean", "none"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--skip-exact-check", action="store_true")
    ap.add_argument("--plan", default="review/r10/PLAN.md")
    ap.add_argument("--expect-L0", type=float, default=None,
                    help="base loss of the stored screen on this pool")
    ap.add_argument("--L0-tol", type=float, default=1e-5)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main():
    a = parse_args()
    t_start = time.time()
    started = utcnow()
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    for arm in arms:
        if arm not in r10.ARMS:
            sys.exit(f"unknown arm {arm}; choose from {r10.ARMS}")
    os.makedirs(a.out, exist_ok=True)
    grid = od.FULL_GRID if a.grid == "full" else od.SMALL_GRID
    if a.gammas:
        grid = [0.0] + sorted({float(x) for x in a.gammas.split(",")
                               if x.strip() and float(x) > 0})
    bary = dict(eta=a.bary_eta, rounds=a.bary_rounds,
                sinkhorn_iters=a.bary_iters, cost_norm=a.cost_norm)
    plan_sha = file_sha(a.plan)
    if plan_sha is None:
        print(f"WARNING: plan file {a.plan} not found; plan sha256 not recorded")

    model, tok = od.load_model(a.model_key, a.revision, a.dtype, a.device)
    n_blocks = len(od.get_blocks(model))
    pool = od.pack_pool(a.pool, tok, a.n_batches, a.batch_seqs, a.seq_len)
    base_losses, probes = od.base_pass(model, pool, a.device,
                                       a.kl_probe_batches)
    L0 = float(base_losses.mean())
    pool_sha = od.sha256_file(a.pool)
    print(f"{a.model_key}@{a.revision} blocks={n_blocks} L0={L0:.6f} "
          f"pool={a.pool} ({a.pool_tag}) sha256={pool_sha[:16]} "
          f"batches={tuple(pool.shape)}", flush=True)
    L0_check = None
    if a.expect_L0 is not None:
        L0_check = dict(expected=a.expect_L0, diff=L0 - a.expect_L0,
                        tol=a.L0_tol)
        print(f"L0 - stored L0 = {L0 - a.expect_L0:+.3e} "
              f"(tolerance {a.L0_tol:g})", flush=True)
        if abs(L0 - a.expect_L0) > a.L0_tol:
            sys.exit("L0 differs from the stored screen: not the same model, "
                     "pool or batches")

    positions = (list(range(n_blocks - 1)) if a.positions == "all"
                 else [int(x) for x in a.positions.split(",")])
    builder = r10.R10Builder(model, a.tau, bary, a.device, verbose=True)
    n_layers_ref = model.config.num_hidden_layers

    # ---- V1: bit-exact gamma = 0 for every arm (first position) ----------
    exact = {}
    if not a.skip_exact_check:
        for arm in arms:
            cand = builder.build(positions[0], arm)
            ok, mx = od.check_exact_recovery(model, pool, positions[0], cand,
                                             a.device)
            h1 = r8.state_hash(cand)
            del cand
            builder.reset()                         # rebuild from scratch
            cand = builder.build(positions[0], arm)
            same = r8.state_hash(cand) == h1
            del cand
            exact[arm] = {"i": positions[0], "bit_exact": ok, "max_abs": mx,
                          "deterministic_rebuild": same}
            print(f"V1 {arm:15s} i={positions[0]}: exact={ok} (max {mx:.3g}); "
                  f"rebuild identical={same}", flush=True)
            if not ok:
                sys.exit(f"V1 FAILED for {arm}: gamma=0 is not bit-exact")
            if not same:
                sys.exit(f"DETERMINISM FAILED for {arm}: two builds differ")
    assert len(od.get_blocks(model)) == n_blocks
    assert model.config.num_hidden_layers == n_layers_ref            # V3

    # ---- screen -------------------------------------------------------------
    n_gam = len(grid)
    res = {arm: {"diffs": np.zeros((len(positions), n_gam, a.n_batches)),
                 "feas": np.zeros((len(positions), n_gam), dtype=bool),
                 "sel_idx": np.zeros(len(positions), dtype=np.int64),
                 "rows": [], "records": {}, "hash": {}, "lo": {},
                 "t_build": {}, "t_eval": {}}
           for arm in arms}
    for pi, i in enumerate(positions):
        for arm in arms:
            t0 = time.time()
            cand = builder.build(i, arm)
            tb = time.time() - t0
            h = r8.state_hash(cand)
            t1 = time.time()
            rec, diffs = od.eval_candidate(model, pool, base_losses, probes, i,
                                           cand, grid, a.device,
                                           a.kl_probe_batches)
            te = time.time() - t1
            del cand
            if a.device.startswith("cuda"):
                torch.cuda.empty_cache()
            assert len(od.get_blocks(model)) == n_blocks              # V3
            assert model.config.num_hidden_layers == n_layers_ref     # V3
            R = res[arm]
            R["diffs"][pi] = diffs
            R["feas"][pi] = [rec[f"{g}"]["feasible"] for g in grid]
            g_star, dL = od.select_gamma(rec)
            gi = grid.index(g_star)
            R["sel_idx"][pi] = gi
            ci = (od.boot_ci(diffs[gi], a.boot_select, seed=1000 + i)
                  if g_star > 0 else [0.0, 0.0])
            lo = lo_constrained_best(rec)
            r1 = rec[f"{grid[-1]}"]
            row = dict(i=i, pair=f"{i+1}-{i+2}", gamma_star=g_star, dL_sel=dL,
                       ci_lo=ci[0], ci_hi=ci[1],
                       KL=rec[f"{g_star}"]["KL"], rep=rec[f"{g_star}"]["rep"],
                       Ceff=r1["Ceff"],
                       lo_gamma=(lo[0] if lo else None),
                       lo_dL=(lo[1] if lo else None),
                       dL_g1=r1["dL_raw"], KL_g1=r1["KL"], rep_g1=r1["rep"])
            R["rows"].append(row)
            R["records"][str(i)] = rec
            R["hash"][str(i)] = h
            R["lo"][str(i)] = lo
            R["t_build"][str(i)] = tb
            R["t_eval"][str(i)] = te
            lo_s = (f"lo: g={lo[0]:<6g} dL={lo[1]:+.3e}" if lo else "lo: none")
            print(f"  {arm:15s} pos {i:>2}: gamma*={g_star:<6g} dL={dL:+.3e} "
                  f"| {lo_s} | dL(g=1)={r1['dL_raw']:+.3e} KL(1)={r1['KL']:.2e} "
                  f"| build {tb:.0f}s eval {te:.0f}s", flush=True)
        builder.reset()

    # ---- per-arm persistence, refinement, selection, locking ----------------
    for arm in arms:
        R = res[arm]
        adir = os.path.join(a.out, arm)
        os.makedirs(adir, exist_ok=True)
        with open(os.path.join(adir, "screen.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(R["rows"][0].keys()))
            w.writeheader()
            for r in R["rows"]:
                w.writerow(r)
        np.savez_compressed(
            os.path.join(adir, "screen.npz"), diffs=R["diffs"],
            feasible=R["feas"], sel_idx=R["sel_idx"], gammas=np.array(grid),
            positions=np.array(positions),
            meta=json.dumps(vars(a) | {"arm": arm, "L0_sel": L0,
                                       "n_blocks": n_blocks}))

        pos_J = [(r["dL_sel"], r["i"]) for r in R["rows"] if r["gamma_star"] > 0]
        best_J = min(pos_J)[1] if pos_J else None
        lo_rank = sorted((v[1], int(k)) for k, v in R["lo"].items()
                         if v is not None and v[1] < 0)
        refine_at = [i for _, i in lo_rank[:a.refine_top]]
        if best_J is not None and best_J not in refine_at and a.refine_top > 0:
            refine_at.append(best_J)

        # screen records on disk before refinement (survive a later failure)
        json.dump(dict(arm=arm, L0_sel=L0, grid=grid, positions=positions,
                       screen=R["rows"], records=R["records"],
                       cand_sha256=R["hash"], lo=R["lo"]),
                  open(os.path.join(adir, "screen_records.json"), "w"),
                  indent=1, default=_jsonable)
        refine = {}
        rdiffs_store = {}
        mismatches = []
        for i in refine_at:
            g_s = R["rows"][positions.index(i)]["gamma_star"]
            rgrid = sorted(set([0.0] + od.REFINE_GRID + [g_s]))
            cand = builder.build(i, arm)
            h = r8.state_hash(cand)
            if h != R["hash"][str(i)]:
                print(f"WARNING {arm} i={i}: rebuilt candidate differs from "
                      "the screened one; recorded", flush=True)
                mismatches.append(dict(stage="refine", i=i))
            rec, diffs = od.eval_candidate(model, pool, base_losses, probes, i,
                                           cand, rgrid, a.device,
                                           a.kl_probe_batches)
            del cand
            if a.device.startswith("cuda"):
                torch.cuda.empty_cache()
            g_ref, dL_ref = od.select_gamma(rec)
            ci = (od.boot_ci(diffs[rgrid.index(g_ref)], a.boot_select,
                             seed=1000 + i) if g_ref > 0 else [0.0, 0.0])
            lo = lo_constrained_best(rec)
            refine[str(i)] = dict(rgrid=rgrid, records=rec, gamma_J=g_ref,
                                  dL_J=dL_ref, ci_J=ci,
                                  lo_gamma=(lo[0] if lo else None),
                                  lo_dL=(lo[1] if lo else None))
            rdiffs_store[f"diffs_i{i}"] = diffs
            rdiffs_store[f"rgrid_i{i}"] = np.array(rgrid)
            print(f"  {arm:15s} refine pos {i:>2}: gamma**={g_ref:<6g} "
                  f"dL={dL_ref:+.3e} | lo: {lo}", flush=True)
        builder.reset()
        if rdiffs_store:
            np.savez_compressed(os.path.join(adir, "refine.npz"),
                                **rdiffs_store)

        # constrained loss-only best over screen cells + refine-only gammas
        cells = []
        for pi, i in enumerate(positions):
            for gi, g in enumerate(grid):
                cells.append((i, g, R["records"][str(i)][f"{g}"],
                              R["diffs"][pi, gi], "screen"))
        for k, rf in refine.items():
            i = int(k)
            for gi, g in enumerate(rf["rgrid"]):
                if g in grid:
                    continue
                cells.append((i, g, rf["records"][f"{g}"],
                              rdiffs_store[f"diffs_i{i}"][gi], "refine"))
        best = None
        for i, g, r, d, src in cells:
            if g == 0.0 or not np.isfinite(r["dL_raw"]):
                continue
            if not (r["KL"] <= od.EPS_KL and r["rep"] <= od.EPS_REP
                    and r["Ceff"] <= od.EPS_EFF):
                continue
            key = (r["dL_raw"], g, i)
            if best is None or key < best[0]:
                best = (key, i, g, r, d, src)
        loss_only = None
        if best is not None and best[3]["dL_raw"] < 0:
            _, i, g, r, d, src = best
            ci = od.boot_ci(d, a.boot_select, seed=1000 + i)
            loss_only = dict(i=i, gamma=g, dL_sel=r["dL_raw"],
                             rel=r["dL_raw"] / L0, ci=ci, KL=r["KL"],
                             rep=r["rep"], Ceff=r["Ceff"], source=src,
                             cand_sha=R["hash"][str(i)])
        n_J_screen = sum(1 for r in R["rows"] if r["gamma_star"] > 0)
        n_J_refine = sum(1 for v in refine.values() if v["gamma_J"] > 0)
        J_sel = None
        if n_J_refine:
            kJ = min((v["dL_J"], int(k)) for k, v in refine.items()
                     if v["gamma_J"] > 0)[1]
            v = refine[str(kJ)]
            J_sel = dict(i=kJ, gamma=v["gamma_J"], dL_sel=v["dL_J"],
                         ci=v["ci_J"], cand_sha=R["hash"][str(kJ)])

        # ---- locking -----------------------------------------------------
        locked = {}
        if not a.no_lock:
            for tag, sel in (("lossonly", loss_only), ("J", J_sel)):
                if sel is None:
                    continue
                i = sel["i"]
                cand = builder.build(i, arm)
                h_lock = r8.state_hash(cand)
                if h_lock != sel["cand_sha"]:
                    print(f"WARNING {arm} i={i}: lock rebuild differs from "
                          "the screened candidate; recorded", flush=True)
                    mismatches.append(dict(stage=f"lock_{tag}", i=i))
                    sel["cand_sha"] = h_lock
                lpath = os.path.join(adir, "locked", f"{arm}_{tag}.pt")
                od.save_locked(lpath, a.model_key, a.revision, i, arm,
                               sel["gamma"], a.tau, 0, cand,
                               extra=dict(selection=tag, pool=a.pool,
                                          pool_tag=a.pool_tag,
                                          dL_sel=sel["dL_sel"],
                                          ci_sel=sel["ci"],
                                          state_sha256=sel["cand_sha"],
                                          bary=bary if arm == "barycenter"
                                          else None))
                locked[tag] = dict(path=lpath, i=i, gamma=sel["gamma"],
                                   state_sha256=sel["cand_sha"],
                                   file_sha256=od.sha256_file(lpath))
                del cand
            builder.reset()

        summary = dict(
            model=od.MODELS.get(a.model_key, a.model_key), revision=a.revision,
            blocks=n_blocks, arm=arm, construction=arm, pool=a.pool,
            pool_tag=a.pool_tag, pool_sha256=pool_sha, n_batches=a.n_batches,
            batch_seqs=a.batch_seqs, seq_len=a.seq_len, L0_sel=L0,
            base_sel_losses=base_losses.tolist(), grid=grid,
            positions=positions, screen=R["rows"], records=R["records"],
            best_i=best_J, n_retained_screen=n_J_screen,
            refine_at=refine_at, refine=refine,
            n_retained_refine=n_J_refine, J_selection=J_sel,
            loss_only=loss_only, locked=locked, cand_sha256=R["hash"],
            t_build_s=R["t_build"], t_eval_s=R["t_eval"],
            exact_recovery=exact.get(arm), rebuild_mismatches=mismatches,
            tau=a.tau,
            bary=bary if arm == "barycenter" else None,
            plan=a.plan, plan_sha256=plan_sha)
        json.dump(summary, open(os.path.join(adir, "summary.json"), "w"),
                  indent=1, default=_jsonable)
        lo_s = (f"i={loss_only['i']} g={loss_only['gamma']} "
                f"dL={loss_only['dL_sel']:+.4e} ({100*loss_only['rel']:+.3f}%)"
                if loss_only else "none (gamma=0)")
        print(f"== {arm}: retained under J: screen {n_J_screen}/"
              f"{len(positions)}, refine {n_J_refine}/{len(refine)}; "
              f"loss-only best: {lo_s}", flush=True)

    meta = dict(argv=sys.argv, started_utc=started, finished_utc=utcnow(),
                wallclock_s=time.time() - t_start, env=env_info(a.device),
                git_head=git_head(), plan=a.plan, plan_sha256=plan_sha,
                otdepth_sha256=file_sha(od.__file__),
                r8_constructions_sha256=file_sha(r8.__file__),
                r10_constructions_sha256=file_sha(r10.__file__),
                runner_sha256=file_sha(__file__), arms=arms,
                L0_check=L0_check,
                pool=a.pool, pool_tag=a.pool_tag, pool_sha256=pool_sha,
                L0=L0, exact_recovery=exact)
    json.dump(meta, open(os.path.join(a.out, "run_meta.json"), "w"),
              indent=1, default=_jsonable)
    print(f"done in {meta['wallclock_s']:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
