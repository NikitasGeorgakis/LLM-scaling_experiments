import json, sys
from collections import defaultdict
N=13
def load(p): return [json.loads(l)["text"] for l in open(p,encoding="utf-8") if l.strip()]
def g(t):
    w=t.split(); return {hash(" ".join(w[k:k+N])) for k in range(len(w)-N+1)}
K=sys.argv[1]
owner=defaultdict(set)
for name in ["C_final","D_sel","E_sel","G_pile"]:
    for j,d in enumerate(load(f"{K}/{name}.jsonl")):
        for x in g(d): owner[x].add((name,j))
for name in ["pool_A","pool_B"]:
    docs=load(f"{K}/{name}.jsonl"); best=(0,None,None)
    for i,d in enumerate(docs):
        gi=g(d); cnt=defaultdict(int)
        for x in gi:
            for o in owner.get(x,()): cnt[o]+=1
        for o,n in cnt.items():
            if n/len(gi)>best[0]: best=(n/len(gi),i,o)
    print(name,"max coverage by single C-G doc: %.1f%%"%(100*best[0]),"record",best[1],"by",best[2])
    toks=sum(len(d.split()) for d in docs); print(name,"total words",toks)
