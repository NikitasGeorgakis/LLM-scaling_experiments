import json, sys, os, re, glob
R = sys.argv[1]
print("== run_meta ==")
for d in ["runs/r8/fwe_sel_otdus", "runs/r8/fwe_sel_ours", "runs/r8/fwe_conf", "runs/r8/pile_H"]:
    m = json.load(open(os.path.join(R, d, "run_meta.json")))
    env = m["env"]
    print(d)
    print("  started", m["started_utc"], "finished", m["finished_utc"], "wall_h %.2f" % (m["wallclock_s"]/3600))
    print("  env", {k: env.get(k) for k in ("torch","transformers","pot","numpy","python","gpu","cuda","tf32_matmul","host")})
    print("  plan", (m.get("plan_sha256") or "")[:16], "otdepth", (m.get("otdepth_sha256") or "")[:16],
          "r8c", (m.get("r8_constructions_sha256") or "")[:16],
          "runner", (m.get("runner_sha256") or m.get("oos_sha256") or "")[:16], "git", m.get("git_head"))
    if "exact_recovery" in m:
        print("  V1:", {k: (v["bit_exact"], v["max_abs"], v.get("deterministic_rebuild")) for k, v in m["exact_recovery"].items()})
    if "pool_sha256" in m:
        print("  pool", m["pool"], m["pool_sha256"][:16], "L0", m["L0"])
print("== summaries ==")
for p in sorted(glob.glob(os.path.join(R, "runs/r8/*/*/summary.json"))):
    S = json.load(open(p))
    print(p.replace(R + "/", ""))
    print("   rev", S["revision"], "blocks", S["blocks"], "pool", S["pool_tag"], S["pool_sha256"][:16], "nb", S["n_batches"],
          "retained", S["n_retained_screen"], S["n_retained_refine"], "refine_at", S["refine_at"],
          "mismatch", S["rebuild_mismatches"], "lossonly", (S["loss_only"] or {}).get("i"), (S["loss_only"] or {}).get("gamma"),
          "locked", list((S.get("locked") or {}).keys()))
print("== preflight ==")
P = json.load(open(os.path.join(R, "review/r8/preflight.json")))
print("passed", P["passed"], "failed", P["failed"], "started", P["started_utc"], "finished", P["finished_utc"])
print("n_params", P["n_params"], "block_params", P["block_params"], "timing", P["timing"])
print("env", P["env"])
for k, v in P["checks"].items():
    vv = {a: b for a, b in v.items() if a not in ("per_position", "per_key", "per_block", "got")}
    print("  ", k, vv)
print("V4", P["checks"]["V4_gauge_fix_function_preserving"]["per_block"])
v2 = P["checks"]["V2_otdus_zero_identity_all_positions"]["per_position"]
print("V2 all identical:", all(x["bit_identical"] for x in v2.values()), "max_abs", max(x["max_abs"] for x in v2.values()), "n", len(v2))
print("V0 got", P["checks"]["V0_config"]["got"], P["checks"]["V0_tokenizer_eos"])
