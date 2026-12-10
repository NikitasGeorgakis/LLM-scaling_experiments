"""Check every number of Table tab:r8 in main.tex against the run outputs."""
import json, os, re, sys
import numpy as np
TEX, R = sys.argv[1], sys.argv[2]
s = open(TEX).read()
tab = s[s.index(r"\texttt{otdus\_released} & 0/15"):s.index(r"\caption{R8: Llama-3.2-1B on post-cutoff")]
rows = [r for r in tab.split("\\\\") if "&" in r]
names = ["otdus_released", "otdus_aligned", "barycenter", "naive", "copy_next"]
O = json.load(open(os.path.join(R, "runs/r8/fwe_conf/oos.json")))
ok = True
num = lambda x: [float(v) for v in re.findall(r"[-+]?\d+\.?\d*", x.replace("$", "").replace("\\,", "").replace("--", " "))]
for row, a in zip(rows, names):
    c = [x.strip() for x in row.split("&")]
    d = "runs/r8/fwe_sel_otdus" if a.startswith("otdus") else "runs/r8/fwe_sel_ours"
    S = json.load(open(os.path.join(R, d, a, "summary.json"))); L0 = S["L0_sel"]; lo = S["loss_only"]
    i, g = num(c[2]); assert (int(i), g) == (lo["i"], lo["gamma"]), (a, c[2])
    v = num(c[3]); ref = [1e5 * lo["dL_sel"], 1e5 * lo["ci"][0], 1e5 * lo["ci"][1]]
    e = O["arms"][a]["lossonly"]; v2 = num(c[4]); ref2 = [1e5 * e["dL_conf"], 1e5 * e["ci"][0], 1e5 * e["ci"][1]]
    g1 = [100 * S["records"][str(k)]["1.0"]["dL_raw"] / L0 for k in S["positions"]]
    m = num(c[5])[0]; rg = num(c[6])
    chk = [np.allclose(v, ref, atol=0.051), np.allclose(v2, ref2, atol=0.051), round(float(np.mean(g1)), 1) == m,
           abs(rg[0] - min(g1)) < 0.051, abs(rg[1] - max(g1)) < (0.51 if max(g1) > 20 else 0.051),
           S["n_retained_screen"] == 0 and S["n_retained_refine"] == 0 and len(S["positions"]) == 15]
    ok &= all(chk)
    print(f"{a:15s} {'OK ' if all(chk) else 'BAD'} sel {np.round(ref,2)} oos {np.round(ref2,2)} g1 mean {np.mean(g1):.2f} [{min(g1):.2f},{max(g1):.2f}] {chk}")
print("TABLE OK" if ok else "TABLE MISMATCH")
