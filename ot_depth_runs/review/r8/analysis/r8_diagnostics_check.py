import json, sys, os
import numpy as np
R = sys.argv[1]
ARMS = ["otdus_released", "otdus_aligned", "barycenter", "naive", "copy_next"]
def S(d, a): return json.load(open(os.path.join(R, d, a, "summary.json")))
print("== cand hashes identical across jobs (fwe_sel vs pile_H) ==")
for a in ARMS:
    d1 = "runs/r8/fwe_sel_otdus" if a.startswith("otdus") else "runs/r8/fwe_sel_ours"
    h1, h2 = S(d1, a)["cand_sha256"], S("runs/r8/pile_H", a)["cand_sha256"]
    print(f"   {a:15s} {sum(h1[k] == h2[k] for k in h1)}/{len(h1)} identical")
print("== C_eff per (arm, position): latency term ==")
base = 0.75 * 60821504 / (1235814400 + 60821504)
for pool, dirs in (("fwe_sel", None), ("pile_H", "runs/r8/pile_H")):
    n = 0; tot = 0; mx = 0
    for a in ARMS:
        d = dirs or ("runs/r8/fwe_sel_otdus" if a.startswith("otdus") else "runs/r8/fwe_sel_ours")
        s = S(d, a)
        for i in s["positions"]:
            c = s["records"][str(i)]["1.0"]["Ceff"]; lat = (c - base) / 0.25
            tot += 1; n += lat > 1e-4; mx = max(mx, lat)
    print(f"   {pool}: cells {tot}, latency term > 0.01%: {n}, max measured latency fraction {100*mx:.2f}%  (param-only Ceff {base:.5f})")
print("== copy_next gamma=1 without position 14 ==")
for pool, d in (("fwe_sel", "runs/r8/fwe_sel_ours"), ("pile_H", "runs/r8/pile_H")):
    s = S(d, "copy_next"); L0 = s["L0_sel"]
    v = [s["records"][str(i)]["1.0"]["dL_raw"] / L0 for i in range(15)]
    print(f"   {pool}: mean all {100*np.mean(v):.2f}%  mean i<14 {100*np.mean(v[:14]):.2f}%  top-half i=7..13 {100*np.mean(v[7:14]):.2f}%  max i<14 {100*max(v[:14]):.2f}%  i=14 {100*v[14]:.1f}%  KL(i=14) {s['records']['14']['1.0']['KL']:.3f}")
print("== OT-DUS diagnostics ==")
D = json.load(open(os.path.join(R, "runs/r8/fwe_sel_otdus/otdus_diagnostics.json")))
D2 = json.load(open(os.path.join(R, "runs/r8/pile_H/otdus_diagnostics.json")))
P = json.load(open(os.path.join(R, "review/r8/preflight.json")))["V5_otdus_diagnostics"]
print("   diagnostics identical across the two screen jobs:", D == D2, "; vs preflight:", D == P)
num = {}; fb = {}; und = {}
for i, di in D.items():
    for ck, d in di["plans"].items():
        if d["numerical_error_break"]: num.setdefault(ck, []).append(int(i))
        if d["kernel_underflow_frac"] > 0: und.setdefault(ck, []).append((int(i), round(d["kernel_underflow_frac"], 4), d["zero_cols"]))
    for k, v in (di.get("aligned", {}).get("_identity_fallback_columns") or {}).items():
        if v: fb.setdefault(k, []).append((int(i), v))
print("   numerical-error stops:", {k: sorted(v) for k, v in num.items()})
print("   kernel underflow (pos, frac, zero cols):", und)
print("   identity fallback columns:", fb)
print("   eff. sources (median over positions; min..max) and n:")
for ck in sorted({c for di in D.values() for c in di["plans"]}):
    es = [di["plans"][ck]["eff_sources_median"] for di in D.values()]
    n = D["7"]["plans"][ck]["shape"]
    it = [di["plans"][ck]["niter"] for di in D.values()]
    nc = sum(di["plans"][ck]["not_converged"] for di in D.values())
    cd = max(di["plans"][ck]["col_marginal_maxdev"] for i, di in D.items() if not di["plans"][ck]["numerical_error_break"])
    print(f"      {ck:32s} n={n} eff median {np.median(es):8.1f} [{min(es):.1f}..{max(es):.1f}] iters med {np.median(it):.0f} nonconv {nc} max col-marg dev (converged plans) {cd:.1e}")
print("   fused diagnostics (median, min..max over 15 positions):")
for var in ("released", "aligned"):
    for key in ["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight","post_attention_layernorm.weight","input_layernorm.weight"]:
        a = [di[var][key].get("aligned_over_prev_norm", float("nan")) for di in D.values()]
        f = [di[var][key]["fused_over_next_norm"] for di in D.values()]
        c = [di[var][key]["cos_fused_next"] for di in D.values()]
        print(f"      {var:8s} {key:34s} aligned/prev med {np.nanmedian(a):.3g} [{np.nanmin(a):.2g}..{np.nanmax(a):.2g}]  fused/next med {np.median(f):.4f} [{min(f):.3f}..{max(f):.3f}]  cos med {np.median(c):.4f} [min {min(c):.4f}]")
