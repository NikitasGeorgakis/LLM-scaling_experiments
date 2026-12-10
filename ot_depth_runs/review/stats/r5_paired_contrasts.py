import json, os, sys, itertools
import numpy as np
D5 = sys.argv[1]
def boot(d, n=10000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)
C = ["copy_next", "hard_ot", "barycenter", "naive"]
rec = {c: json.load(open(os.path.join(D5, f"records_{c}.json"))) for c in C}
dif = {c: np.load(os.path.join(D5, f"diffs_{c}.npy")) for c in C}
grid = rec["barycenter"]["grid"]; print("grid", grid, "shape", dif["barycenter"].shape, "pool", rec["barycenter"]["pool"], "keys", list(rec["barycenter"].keys()))
L0 = rec["barycenter"].get("L0_sel") or rec["barycenter"].get("L0")
print("L0", L0)
for g in (0.1, 0.2, 0.5, 1.0):
    gi = grid.index(g)
    print(f"gamma={g}: " + "  ".join(f"{c} {1e3*dif[c][gi].mean():+.2f}" for c in C) + "  (1e-3 nats)")
    for a, b in itertools.combinations(C, 2):
        d = dif[a][gi] - dif[b][gi]; lo, hi = boot(d)
        flag = "*" if (lo > 0 or hi < 0) else " "
        print(f"     {a:10s} - {b:10s}: {1e3*d.mean():+.2f} [{1e3*lo:+.2f},{1e3*hi:+.2f}] {flag}")
