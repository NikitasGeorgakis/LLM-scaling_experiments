#!/usr/bin/env python3
"""R8 preflight on the real model (review/r8/PLAN.md, Section 8): checks V1-V5
and a timing estimate, before any screen job is submitted.

  V0  model and tokenizer are the expected Llama-3.2-1B (shapes, vocab, tying)
  V1  gamma = 0 is bit-exact for every arm (at --v1-position)
  V2  otdus_zero inserted at gamma = 1 leaves the logits bit-identical
      (every position)
  V3  block list and config.num_hidden_layers restored after every insertion
  V4  SwiGLU gauge fix is function-preserving and gives ||up_r|| = 1
  V5  OT-DUS plan and fusion diagnostics (released and aligned, every position)
  V5b same plans computed on CPU (as the released script does) and on GPU, at
      one position: maximum relative difference of the fused weights
  T   forward-pass time and the projected GPU time of each job

Writes --out (JSON) and exits non-zero if any check fails.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import otdepth as od
import r8_constructions as r8
from run_screen_r8 import _jsonable, env_info, file_sha, git_head, utcnow

EXPECTED = dict(model_type="llama", num_hidden_layers=16, hidden_size=2048,
                intermediate_size=8192, num_attention_heads=32,
                num_key_value_heads=8, vocab_size=128256,
                tie_word_embeddings=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-batches", type=int, default=2)
    ap.add_argument("--batch-seqs", type=int, default=od.BATCH_SEQS)
    ap.add_argument("--seq-len", type=int, default=od.SEQ_LEN)
    ap.add_argument("--arms", default=",".join(r8.ARMS))
    ap.add_argument("--v1-position", type=int, default=7)
    ap.add_argument("--v4-positions", default="0,7,14")
    ap.add_argument("--cpu-check-position", type=int, default=7,
                    help="-1 to skip the CPU-vs-GPU plan comparison")
    ap.add_argument("--no-expect", action="store_true",
                    help="skip V0 (tiny test models)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--plan", default="review/r8/PLAN.md")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main():
    a = parse_args()
    t_start = time.time()
    rep = dict(started_utc=utcnow(), argv=sys.argv, checks={}, env=env_info(
        a.device), git_head=git_head(), plan_sha256=file_sha(a.plan),
        otdepth_sha256=file_sha(od.__file__),
        r8_constructions_sha256=file_sha(r8.__file__))
    fails = []

    def check(name, ok, **info):
        rep["checks"][name] = dict(ok=bool(ok), **info)
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {info if info else ''}",
              flush=True)
        if not ok:
            fails.append(name)

    model, tok = od.load_model(a.model_key, a.revision, a.dtype, a.device)
    cfg = model.config
    n_blocks = len(od.get_blocks(model))
    if not a.no_expect:
        got = {k: getattr(cfg, k, None) for k in EXPECTED}
        check("V0_config", got == EXPECTED, got=got)
        check("V0_tokenizer_eos", tok.eos_token_id == 128001,
              eos=tok.eos_token_id, bos=tok.bos_token_id)
    rep["n_params"] = sum(p.numel() for p in model.parameters())
    rep["block_params"] = sum(p.numel() for p in od.get_blocks(model)[0]
                              .parameters())

    pool = od.pack_pool(a.pool, tok, a.n_batches, a.batch_seqs, a.seq_len)
    x0 = pool[0]

    # ---- T: timing ---------------------------------------------------------
    sync = (torch.cuda.synchronize if a.device.startswith("cuda")
            else (lambda: None))
    with torch.no_grad():
        od.batch_nll(model, x0, a.device)          # warm-up
        sync()
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            od.batch_nll(model, x0, a.device)
            sync()
            ts.append(time.perf_counter() - t0)
    t_fwd = float(np.median(ts))
    n_pos = n_blocks - 1
    per_cell = (10 * 25 + 30) * t_fwd             # 10 gammas x 25 batches + C_eff
    proj = {"forward_s": t_fwd, "per_arm_position_eval_s": per_cell,
            "screen_per_arm_h": n_pos * per_cell / 3600,
            "refine_per_arm_h": 4 * per_cell / 3600}
    rep["timing"] = proj
    print(f"[INFO] forward {t_fwd:.3f}s; screen ~{proj['screen_per_arm_h']:.2f} "
          f"GPU-h per arm (+{proj['refine_per_arm_h']:.2f} refine)", flush=True)

    arms = [s for s in a.arms.split(",") if s]
    builder = r8.R8Builder(model, otdus_device=a.device)

    # ---- V1 -----------------------------------------------------------------
    for arm in arms:
        t0 = time.time()
        cand = builder.build(a.v1_position, arm)
        ok, mx = od.check_exact_recovery(model, pool, a.v1_position, cand,
                                         a.device)
        check(f"V1_{arm}", ok, i=a.v1_position, max_abs=mx,
              build_s=time.time() - t0)
        h1 = r8.state_hash(cand)
        del cand
        builder.reset()
        cand = builder.build(a.v1_position, arm)
        check(f"D_{arm}_rebuild_identical", r8.state_hash(cand) == h1,
              i=a.v1_position)
        del cand
    builder.reset()

    # ---- V2 + V5 (all positions) + V3 -----------------------------------------
    xs = x0[:2]
    v2 = {}
    for i in range(n_pos):
        t0 = time.time()
        cand = builder.build(i, "otdus_zero")
        ok, mx = r8.check_identity_insertion(model, xs, i, cand, a.device, 1.0)
        v2[str(i)] = dict(bit_identical=ok, max_abs=mx)
        del cand
        for arm in ("otdus_released", "otdus_aligned"):
            c = builder.build(i, arm)       # records fused diagnostics (V5)
            del c
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"  V2 i={i:>2}: identical={ok} (max {mx:.2e}) "
              f"[{time.time()-t0:.0f}s]", flush=True)
    check("V2_otdus_zero_identity_all_positions",
          all(v["bit_identical"] for v in v2.values()), per_position=v2)
    check("V3_blocks_restored", len(od.get_blocks(model)) == n_blocks
          and model.config.num_hidden_layers == n_blocks,
          n_blocks=n_blocks, num_hidden_layers=model.config.num_hidden_layers)
    rep["V5_otdus_diagnostics"] = builder.diag

    # summarise V5
    summ = {}
    for i, di in builder.diag.items():
        for ck, d in di.get("plans", {}).items():
            s = summ.setdefault(ck, dict(niter=[], numerr=0, nonconv=0,
                                         coldev=[], underflow=[]))
            s["niter"].append(d["niter"])
            s["numerr"] += int(d["numerical_error_break"])
            s["nonconv"] += int(d["not_converged"])
            s["coldev"].append(d["col_marginal_maxdev"])
            s["underflow"].append(d["kernel_underflow_frac"])
        for var in ("released", "aligned"):
            for key, d in di.get(var, {}).items():
                if key.startswith("_"):
                    continue
                s = summ.setdefault(f"{key}|{var}|fused",
                                    dict(aligned_over_prev=[], fused_over_next=[],
                                         cos_fused_next=[]))
                s["aligned_over_prev"].append(d.get("aligned_over_prev_norm",
                                                    float("nan")))
                s["fused_over_next"].append(d["fused_over_next_norm"])
                s["cos_fused_next"].append(d["cos_fused_next"])
    v5 = {}
    for k, s in summ.items():
        v5[k] = {kk: (float(np.nanmedian(v)) if isinstance(v, list) else v)
                 for kk, v in s.items()}
    rep["V5_summary_medians"] = v5
    print("[INFO] V5 medians over positions:", flush=True)
    for k in sorted(v5):
        print(f"    {k:55s} {v5[k]}", flush=True)
    check("V5_diagnostics_recorded", len(builder.diag) == n_pos,
          positions=len(builder.diag))
    builder.reset()

    # ---- V4 -------------------------------------------------------------------
    v4 = {}
    for i in [int(s) for s in a.v4_positions.split(",") if s]:
        if i >= n_blocks:
            continue
        rel, dev = r8.gauge_fix_function_check(od.get_blocks(model)[i])
        v4[str(i)] = dict(rel_change=rel, up_norm_maxdev=dev)
    check("V4_gauge_fix_function_preserving",
          all(v["rel_change"] <= 1e-5 and v["up_norm_maxdev"] <= 1e-5
              for v in v4.values()), per_block=v4)

    # ---- V5b: CPU vs GPU plans --------------------------------------------------
    p = a.cpu_check_position
    if p >= 0 and a.device.startswith("cuda"):
        blocks = od.get_blocks(model)
        sd1, sd2 = blocks[p].state_dict(), blocks[p + 1].state_dict()
        out = {}
        cache_g, cache_c = {}, {}          # shared plans reused across variants
        for variant in ("released", "aligned"):
            t0 = time.time()
            fg = r8.otdus_fuse(sd1, sd2, variant, cache_g, device=a.device)
            fc = r8.otdus_fuse(sd1, sd2, variant, cache_c, device="cpu")
            out[variant] = {k: float(((fg[k].cpu() - fc[k]).norm()
                                      / fc[k].norm().clamp_min(1e-30)).item())
                            for k in fc}
            out[variant]["_seconds"] = time.time() - t0
            print(f"  V5b {variant}: max rel diff "
                  f"{max(v for k, v in out[variant].items() if k[0] != '_'):.2e}"
                  f" [{out[variant]['_seconds']:.0f}s]", flush=True)
        worst = max(v for var in out.values() for k, v in var.items()
                    if k[0] != "_")
        # informational: GPU and CPU summation orders differ; the screen uses GPU
        rep["checks"]["V5b_cpu_vs_gpu"] = dict(ok=True, position=p,
                                               worst_rel=worst, per_key=out)
        print(f"[INFO] V5b CPU vs GPU fused weights: worst relative "
              f"difference {worst:.2e}", flush=True)

    rep["finished_utc"] = utcnow()
    rep["wallclock_s"] = time.time() - t_start
    rep["passed"] = not fails
    rep["failed"] = fails
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=_jsonable)
    print("PREFLIGHT PASSED" if not fails else f"PREFLIGHT FAILED: {fails}",
          flush=True)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
