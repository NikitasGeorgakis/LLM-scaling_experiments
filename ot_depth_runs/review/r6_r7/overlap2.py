"""Read-only pairwise overlap of jsonl pools: exact-doc hashes and word 13-grams.
No text normalisation beyond whitespace splitting. Reports doc indices (0-based line order)."""
import hashlib, itertools, json, sys
from collections import defaultdict
from pathlib import Path

N = 13


def load(path):
    docs, bad = [], []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            try:
                docs.append(json.loads(s)["text"])
            except (json.JSONDecodeError, KeyError) as e:
                bad.append((ln, type(e).__name__, len(line)))
    return docs, bad


def grams(text):
    w = text.split()
    return {hash(" ".join(w[i:i + N])) for i in range(len(w) - N + 1)}


pools = {}
for p in sys.argv[1:]:
    p = Path(p)
    docs, bad = load(p)
    exact = [hashlib.sha256(d.encode("utf-8")).hexdigest() for d in docs]
    dg = [grams(d) for d in docs]
    owner = defaultdict(set)
    for i, g in enumerate(dg):
        for x in g:
            owner[x].add(i)
    dup_within = len(exact) - len(set(exact))
    pools[p.stem] = dict(docs=docs, exact=exact, dg=dg, owner=owner)
    print(f"POOL {p.stem}: docs={len(docs)} bad_lines={bad} dup_within={dup_within} "
          f"distinct_13grams={len(owner)}")

print()
print("PAIR|exact_common|common_13grams|pct_of_X|pct_of_Y|jaccard|X_docs_touch|Y_docs_touch")
details = []
for a, b in itertools.combinations(pools, 2):
    X, Y = pools[a], pools[b]
    ymap = defaultdict(list)
    for j, e in enumerate(Y["exact"]):
        ymap[e].append(j)
    exact_pairs = [(i, j) for i, e in enumerate(X["exact"]) for j in ymap.get(e, [])]
    common = X["owner"].keys() & Y["owner"].keys()
    c = len(common)
    nx, ny = len(X["owner"]), len(Y["owner"])
    union = nx + ny - c
    pair_counts = defaultdict(int)
    for g in common:
        for i in X["owner"][g]:
            for j in Y["owner"][g]:
                pair_counts[(i, j)] += 1
    tx = len({i for i, _ in pair_counts})
    ty = len({j for _, j in pair_counts})
    print(f"{a} x {b}|{len(exact_pairs)}|{c}|{100*c/max(nx,1):.4f}|{100*c/max(ny,1):.4f}|"
          f"{100*c/max(union,1):.4f}|{tx}/{len(X['docs'])}|{ty}/{len(Y['docs'])}")
    details.append((a, b, exact_pairs, pair_counts))

print()
for a, b, ep, pc in details:
    if not ep and not pc:
        continue
    print(f"== {a} x {b}")
    if ep:
        print("  exact doc pairs (X_idx, Y_idx):", ep)
    exact_set = set(ep)
    top = sorted(pc.items(), key=lambda kv: -kv[1])
    print(f"  doc pairs sharing 13-grams: {len(pc)}; top 15 (X_idx, Y_idx, n, exact?):")
    for (i, j), n in top[:15]:
        X, Y = pools[a], pools[b]
        frac = n / max(len(X["dg"][i]), 1)
        print(f"    {i:5d} {j:5d} n={n:6d} ({100*frac:5.1f}% of X doc) exact={(i, j) in exact_set} "
              f"| {X['docs'][i][:60]!r}")
