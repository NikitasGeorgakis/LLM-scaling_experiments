#!/usr/bin/env python3
"""R9d: composition of the evaluated tokens of each pool, per tokenizer
(review/r9/PLAN.md, item 4; external review of 14 Dec 2026, p. 6).

A screen evaluates the first n_batches x 8 x 1024 tokens of a pool, packed by
otdepth.pack_pool (documents in file order, EOS after each, truncated at the
budget). Table 19 of the paper gives the Pile subsets of whole pools by
document; this script gives, for each pool and tokenizer, the tokens that are
actually evaluated: how many documents they come from, their split by Pile
subset, the share of the largest documents, and the documents of every batch.

Two steps:

  labels  (login node, needs the network)  the Pile subset of every document,
          recovered by re-streaming each pool's source exactly as
          pool_components.py does (manifest ranges; every rebuilt line must
          equal the pool file's line). For pool_A, whose first 200 records are
          1024-token blocks of otbli's shuffled stream, the stream is replayed
          as in pool_A_components.py and every record is mapped to the
          documents (and their GPT-2 token counts) it was cut from.
  tokens  (offline)  packs each pool with each tokenizer and writes the
          statistics. For pool_A under a tokenizer other than GPT-2's, a
          record's tokens are split between its source documents in
          proportion to their GPT-2 tokens (an approximation, flagged).

usage (from ot_depth_runs/):
  python3 r9_pool_tokens.py labels --out review/r9/pool_doc_subsets.json
  python3 r9_pool_tokens.py tokens --labels review/r9/pool_doc_subsets.json \
      --out runs/r9/pool_tokens
"""
import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict

DEFAULT_MANIFEST_POOLS = (
    ("pools/manifest.json", ("C_final", "D_sel", "E_sel")),
    ("pools_heldout/manifest.json", ("H_sel",)),
)
# name: (path, n_batches, which tokenizers)
DEFAULT_SPECS = (
    ("pool_A", "pools/pool_A.jsonl", 25, ("gpt2", "pythia")),
    ("C_final", "pools/C_final.jsonl", 40, ("gpt2",)),
    ("D_sel", "pools/D_sel.jsonl", 25, ("gpt2", "pythia")),
    ("E_sel", "pools/E_sel.jsonl", 25, ("gpt2",)),
    ("H_sel", "pools_heldout/H_sel.jsonl", 25, ("gpt2", "pythia", "llama")),
    ("L_sel", "pools_r8/L_sel.jsonl", 25, ("llama",)),
    ("L_conf", "pools_r8/L_conf.jsonl", 40, ("llama",)),
)
DEFAULT_TOKENIZERS = {"gpt2": "openai-community/gpt2-large",
                      "pythia": "EleutherAI/pythia-410m",
                      "llama": "meta-llama/Llama-3.2-1B"}
BATCH_SEQS, SEQ_LEN = 8, 1024


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------

def labels_from_manifest(manifest_path, names, root=".", examples=None):
    """{pool: {"subsets": [...], ...}} for the named pools of one manifest.
    examples(source, data_files) -> iterator of (text, subset); default:
    pool_components.iter_examples (the stream the pools were cut from)."""
    import pool_components as pc
    examples = examples or pc.iter_examples
    manifest = json.load(open(manifest_path))
    found = {}
    for run in pc._runs(manifest):
        pools = sorted((p for p in run["pools"] if p["name"] in names),
                       key=lambda p: p["source_index_start"])
        if not pools:
            continue
        end = max(p["source_index_end"] for p in pools)
        st = {}
        for p in pools:
            path = os.path.join(root, p["path"])
            st[p["name"]] = {"f": open(path, encoding="utf-8"),
                             "h": hashlib.sha256(), "subsets": [],
                             "mismatch": 0, "path": p["path"],
                             "sha256_manifest": p["sha256"], "docs": p["docs"]}
        for idx, (text, subset) in enumerate(examples(run["source"],
                                                      run.get("data_files"))):
            if idx >= end:
                break
            for p in pools:
                if p["source_index_start"] <= idx < p["source_index_end"]:
                    if len(text) >= run["min_chars"]:
                        s = st[p["name"]]
                        line = json.dumps({"text": text}) + "\n"
                        s["h"].update(line.encode())
                        if s["f"].readline() != line:
                            s["mismatch"] += 1
                        s["subsets"].append(subset if subset is not None else "n/a")
                    break
        for name, s in st.items():
            rest = s["f"].read()
            s["f"].close()
            sha = s["h"].hexdigest()
            ok = (sha == s["sha256_manifest"] and s["mismatch"] == 0
                  and not rest.strip() and len(s["subsets"]) == s["docs"])
            found[name] = {"path": s["path"], "docs": len(s["subsets"]),
                           "sha256_rebuilt": sha,
                           "sha256_manifest": s["sha256_manifest"],
                           "line_mismatches": s["mismatch"], "reproduced": ok,
                           "subsets": s["subsets"]}
            print(f"  {name:10s} docs={len(s['subsets'])} reproduced={ok}",
                  flush=True)
    missing = set(names) - set(found)
    if missing:
        raise SystemExit(f"pools {sorted(missing)} not in {manifest_path}")
    return found


def labels_pool_a(pool_path, tokenizer_name, max_docs, stream=None):
    """Replay of otbli's build_pools for records 0-199 of pool_A and exact
    matching of the padding records, as pool_A_components.py; returns for
    every record its source documents [stream index, subset, GPT-2 tokens]."""
    import pool_A_components as pa
    from transformers import AutoTokenizer
    stream = stream or pa.stream
    recs = [json.loads(l)["text"] for l in open(pool_path, encoding="utf-8")
            if l.strip()]
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    eos = tok.eos_token_id
    docs, subs = [], []
    buf, owner, blocks, block_owner = [], [], [], []
    for d_idx, (text, sub) in enumerate(stream(max_docs)):
        docs.append(text)
        subs.append(sub)
        if len(blocks) < pa.N_SEL_BLOCKS and text:
            ids = tok(text, add_special_tokens=False).input_ids
            buf.extend(ids)
            buf.append(eos)
            owner.extend([d_idx] * (len(ids) + 1))
            while len(buf) >= pa.BLOCK_LEN and len(blocks) < pa.N_SEL_BLOCKS:
                blocks.append(buf[:pa.BLOCK_LEN])
                block_owner.append(owner[:pa.BLOCK_LEN])
                buf, owner = buf[pa.BLOCK_LEN:], owner[pa.BLOCK_LEN:]
    decoded = tok.batch_decode(blocks, skip_special_tokens=True)
    out, how = [], Counter()
    for r in range(min(pa.N_ORIG, len(recs))):
        if r < len(decoded) and decoded[r] == recs[r]:
            cnt = Counter(o for o, t in zip(block_owner[r], blocks[r]) if t != eos)
            out.append([[d, subs[d], n] for d, n in sorted(cnt.items())])
            how["exact"] += 1
        else:
            out.append(None)
            how["unmatched"] += 1
    pos_of = defaultdict(list)
    for d, t in enumerate(docs):
        pos_of[t].append(d)
    for r in range(pa.N_ORIG, len(recs)):
        cands = [d for d in pos_of.get(recs[r], []) if d >= pa.PAD_SKIP]
        if cands:
            out.append([[cands[0], subs[cands[0]], None]])
            how["exact_padding"] += 1
        else:
            out.append(None)
            how["unmatched_padding"] += 1
    print(f"  pool_A: {dict(how)} of {len(recs)} records; streamed {len(docs)}",
          flush=True)
    return {"path": pool_path, "records": len(recs), "matched": dict(how),
            "streamed_docs": len(docs), "sha256": sha256_file(pool_path),
            "record_sources": out}


def cmd_labels(a):
    t0 = time.time()
    res = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "pools": {}}
    specs = DEFAULT_MANIFEST_POOLS
    if a.manifest:
        specs = [(m.split("=")[0], tuple(m.split("=")[1].split(",")))
                 for m in a.manifest]
    for mpath, names in specs:
        print(f"streaming for {mpath}: {names}", flush=True)
        res["pools"].update(labels_from_manifest(mpath, names, a.root))
    if a.pool_a:
        print("replaying the stream of pool_A", flush=True)
        res["pool_A"] = labels_pool_a(a.pool_a, a.pool_a_tokenizer, a.max_docs)
    res["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    bad = [n for n, p in res["pools"].items() if not p["reproduced"]]
    print(f"-> {a.out} ({res['seconds']:.0f} s)")
    if bad:
        raise SystemExit(f"not reproduced exactly: {bad}")


# ---------------------------------------------------------------------------
# tokens
# ---------------------------------------------------------------------------

def pack_accounting(path, tok, n_batches, batch_seqs=BATCH_SEQS, seq_len=SEQ_LEN):
    """Tokens that otdepth.pack_pool takes from each line of the pool file:
    [(line index, tokens taken, first token offset)], plus the total."""
    need = n_batches * batch_seqs * seq_len
    used = 0
    taken = []
    with open(path, encoding="utf-8") as f:
        k = -1
        for line in f:
            if not line.strip():
                continue
            k += 1
            n = len(tok(json.loads(line)["text"], add_special_tokens=False)
                    .input_ids) + 1
            t = min(n, need - used)
            taken.append((k, t, used))
            used += t
            if used >= need:
                break
    if used < need:
        raise SystemExit(f"{path}: {used} tokens < {need}")
    return taken, need


def summarize(name, tk_name, taken, need, sources, approx, batch_tokens):
    """sources(line) -> [(doc id, subset, weight)] (weights split the line's
    tokens; one entry for whole documents)."""
    doc_tok = Counter()
    doc_sub = {}
    batches = defaultdict(Counter)
    for k, t, start in taken:
        src = sources(k)
        wsum = sum(w for _, _, w in src)
        # split the line's tokens over its documents, then over batches
        alloc = []
        rem = t
        for j, (d, s, w) in enumerate(src):
            n = rem if j == len(src) - 1 else int(round(t * w / wsum))
            n = min(n, rem)
            alloc.append((d, s, n))
            rem -= n
        off = start
        for d, s, n in alloc:
            doc_tok[d] += n
            doc_sub[d] = s
            pos = off
            while n > 0:
                b = pos // batch_tokens
                take = min(n, (b + 1) * batch_tokens - pos)
                batches[b][d] += take
                pos += take
                n -= take
            off = pos
    total = sum(doc_tok.values())
    assert total == need, (total, need)
    sub_tok = Counter()
    for d, n in doc_tok.items():
        sub_tok[doc_sub[d]] += n
    sub_doc = Counter(doc_sub[d] for d in doc_tok)
    top = doc_tok.most_common()
    shares = [n / total for _, n in top]
    per_batch = []
    for b in sorted(batches):
        c = batches[b]
        bt = sum(c.values())
        d0, n0 = c.most_common(1)[0]
        sb = Counter()
        for d, n in c.items():
            sb[doc_sub[d]] += n
        s0, ns0 = sb.most_common(1)[0]
        per_batch.append({"batch": b, "docs": len(c), "max_doc_share": n0 / bt,
                          "max_doc": d0, "dominant_subset": s0,
                          "dominant_subset_share": ns0 / bt,
                          "doc_tokens": sorted(c.items(), key=lambda x: -x[1])})
    return {
        "pool": name, "tokenizer": tk_name, "tokens": total,
        "lines_used": len(taken), "documents": len(doc_tok),
        "approximate_attribution": approx,
        "subset_share_tokens": {k: v / total for k, v in sub_tok.most_common()},
        "subset_share_documents": {k: v / len(doc_tok)
                                   for k, v in sub_doc.most_common()},
        "top_documents": [{"doc": d, "subset": doc_sub[d], "tokens": n,
                           "share": n / total} for d, n in top[:15]],
        "share_top1": sum(shares[:1]), "share_top5": sum(shares[:5]),
        "share_top10": sum(shares[:10]),
        "effective_documents": 1.0 / sum(s * s for s in shares),
        "batches": per_batch,
        "batch_max_doc_share_median": sorted(x["max_doc_share"]
                                             for x in per_batch)[len(per_batch) // 2],
        "batches_one_doc_over_half": sum(x["max_doc_share"] > 0.5
                                         for x in per_batch)}


def cmd_tokens(a):
    from transformers import AutoTokenizer
    labels = json.load(open(a.labels)) if a.labels else {"pools": {}}
    tks = dict(DEFAULT_TOKENIZERS)
    for t in a.tokenizer or []:
        k, v = t.split("=", 1)
        tks[k] = v
    specs = DEFAULT_SPECS
    if a.spec:
        specs = []
        for s in a.spec:
            name, path, nb, which = s.split(":")
            specs.append((name, path, int(nb), tuple(which.split(","))))
    loaded = {}
    results = []
    for name, path, nb, which in specs:
        if not os.path.exists(path):
            print(f"skip {name}: {path} not found", flush=True)
            continue
        sha = sha256_file(path)
        for tk_key in which:
            if tk_key not in loaded:
                spec = tks[tk_key]
                rev = None
                if "@" in spec:
                    spec, rev = spec.split("@", 1)
                loaded[tk_key] = AutoTokenizer.from_pretrained(spec, revision=rev)
            tok = loaded[tk_key]
            taken, need = pack_accounting(path, tok, nb)
            approx = False
            if name == "pool_A" and "pool_A" in labels:
                rs = labels["pool_A"]["record_sources"]
                if labels["pool_A"]["sha256"] != sha:
                    raise SystemExit("pool_A changed since the labels were made")
                approx = tk_key != "gpt2"

                def sources(k, rs=rs):
                    src = rs[k]
                    if src is None:
                        return [(f"A:unmatched:{k}", "unmatched", 1)]
                    return [(f"pile:{d}", s, (n if n is not None else 1))
                            for d, s, n in src]
            elif name in labels.get("pools", {}):
                L = labels["pools"][name]
                if L["sha256_manifest"] != sha:
                    raise SystemExit(f"{name} changed since the labels were made")
                sub = L["subsets"]

                def sources(k, sub=sub, name=name):
                    return [(f"{name}:{k}", sub[k], 1)]
            else:
                def sources(k, name=name):
                    return [(f"{name}:{k}", "n/a", 1)]
            S = summarize(name, tk_key, taken, need, sources, approx,
                          BATCH_SEQS * SEQ_LEN)
            S.update({"path": path, "sha256": sha, "n_batches": nb,
                      "tokenizer_name": tks[tk_key]})
            results.append(S)
            top = ", ".join(f"{x['subset']} {100 * x['share']:.1f}%"
                            for x in S["top_documents"][:3])
            subs = ", ".join(f"{k} {100 * v:.1f}%"
                             for k, v in list(S["subset_share_tokens"].items())[:4])
            print(f"{name:8s} {tk_key:6s} tokens={S['tokens']} documents="
                  f"{S['documents']} top1/5/10={100 * S['share_top1']:.1f}/"
                  f"{100 * S['share_top5']:.1f}/{100 * S['share_top10']:.1f}% "
                  f"eff.docs={S['effective_documents']:.0f} | top: {top} | "
                  f"{subs}{' (approx.)' if approx else ''}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"results": results, "labels": a.labels,
               "labels_sha256": sha256_file(a.labels) if a.labels else None},
              open(os.path.join(a.out, "pool_tokens.json"), "w"), indent=1)
    print(f"-> {a.out}/pool_tokens.json")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("labels")
    p.add_argument("--manifest", action="append",
                   help="manifest=pool,pool (default: C, D, E and H)")
    p.add_argument("--root", default=".")
    p.add_argument("--pool-a", default="pools/pool_A.jsonl",
                   help="'' to skip the pool_A replay")
    p.add_argument("--pool-a-tokenizer", default="openai-community/gpt2-large")
    p.add_argument("--max-docs", type=int, default=3000)
    p.add_argument("--out", required=True)
    p = sp.add_parser("tokens")
    p.add_argument("--labels", default=None)
    p.add_argument("--spec", action="append",
                   help="name:path:n_batches:tok1,tok2 (default: the pools of the paper)")
    p.add_argument("--tokenizer", action="append",
                   help="key=hub_id[@revision] (defaults: gpt2, pythia, llama)")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_labels(a) if a.cmd == "labels" else cmd_tokens(a)


if __name__ == "__main__":
    main()
