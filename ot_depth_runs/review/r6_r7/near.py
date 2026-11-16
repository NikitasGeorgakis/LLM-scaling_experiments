"""List cross-pool doc pairs where shared 13-grams cover >= THR of either doc."""
import itertools, json, sys
from collections import defaultdict
from pathlib import Path
N, THR = 13, 0.5
pools = {}
for p in map(Path, sys.argv[1:]):
    docs = [json.loads(l)["text"] for l in open(p, encoding="utf-8") if l.strip()]
    dg = []
    owner = defaultdict(set)
    for i, d in enumerate(docs):
        w = d.split(); g = {hash(" ".join(w[k:k+N])) for k in range(len(w)-N+1)}
        dg.append(g)
        for x in g: owner[x].add(i)
    pools[p.stem] = (docs, dg, owner)
for a, b in itertools.combinations(pools, 2):
    (dA, gA, oA), (dB, gB, oB) = pools[a], pools[b]
    pc = defaultdict(int)
    for g in oA.keys() & oB.keys():
        for i in oA[g]:
            for j in oB[g]: pc[(i, j)] += 1
    rows = [(i, j, n, n/len(gA[i]), n/len(gB[j])) for (i, j), n in pc.items()
            if n/len(gA[i]) >= THR or n/len(gB[j]) >= THR]
    for i, j, n, fa, fb in sorted(rows, key=lambda r: -max(r[3], r[4])):
        print(f"{a}[{i}] x {b}[{j}] n={n} cov_X={100*fa:.1f}% cov_Y={100*fb:.1f}% "
              f"words={len(dA[i].split())}/{len(dB[j].split())} | {dA[i][:50]!r} | {dB[j][:50]!r}")
