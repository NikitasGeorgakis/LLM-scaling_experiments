#!/usr/bin/env python3
"""Pile-subset composition (meta.pile_set_name) of pools/pool_A.jsonl.

pool_A has no manifest and stores only text, so this script regenerates the
otbli document stream it came from and matches every record to its source
document(s):

  stream    otbli/otbli/data.py::_doc_stream: load_dataset(
            "monology/pile-uncopyrighted", split="train", streaming=True)
            .shuffle(seed=1234, buffer_size=10_000) -- the same call, so the
            same shard shuffling and buffer shuffling for a given datasets
            version. Here the examples keep their "meta".
  0-199     the selection split of otbli's pools_gpt2-large_seed1234.pt,
            decoded (export_pools_jsonl.py): 1024-token BLOCKS, not documents.
            otbli.data.build_pools is replayed exactly (gpt2-large tokenizer,
            add_special_tokens=False, EOS after every non-empty document,
            consecutive 1024-token blocks), so for each block it is known
            which documents contributed which tokens. A record is "exact" if
            batch_decode(block, skip_special_tokens=True) equals it. Otherwise
            it falls back to a normalized-substring match against the stream
            documents ("normalized").
  200-349   padding appended by pad_pools.py: whole documents from the same
            stream (positions >= 450, len >= 200 chars), written verbatim.
            Matched by exact text, then by normalized prefix.

Composition is reported separately for 0-199 (by tokens, by blocks' dominant
document, and by distinct contributing documents) and for 200-349 (by
document), together with how many records were matched and how.

Optional --cache <pools_gpt2-large_seed1234.pt> also compares the replayed
token blocks with the cached selection tensor element by element (the
strongest check that the stream was reproduced).

Login node (network; streams ~10k Pile documents to fill the shuffle buffer):
    source $HOME/venvs/otbli/bin/activate
    export HF_HOME=/scratch/georgaki/hf_cache
    python3 pool_A_components.py --pool pools/pool_A.jsonl \
        --cache ~/otbli/results/pools_gpt2-large_seed1234.pt \
        --out review/r4b/components_pool_A.json
"""
import argparse
import json
import re
from collections import Counter, defaultdict

DATASET = "monology/pile-uncopyrighted"
SEED = 1234
BUFFER = 10_000
BLOCK_LEN, BATCH, N_SEL = 1024, 8, 25          # otbli DataConfig
N_SEL_BLOCKS = N_SEL * BATCH                   # 200 -> records 0..199
PAD_SKIP, PAD_MIN_CHARS = 450, 200             # pad_pools.py
N_ORIG = 200


def norm(s):
    """Whitespace- and spacing-insensitive form (decode/re-encode can change
    spaces around punctuation; cut multi-byte characters decode to U+FFFD)."""
    s = s.replace("�", "")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r" ([.,;:!?'\")\]}])", r"\1", s)
    return s.strip()


def subset_of(ex):
    meta = ex.get("meta")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError:
            meta = None
    return (meta or {}).get("pile_set_name") or "n/a"


def stream(max_docs):
    from datasets import load_dataset
    ds = load_dataset(DATASET, split="train", streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=BUFFER)   # as otbli/data.py
    for k, ex in enumerate(ds):
        if k >= max_docs:
            break
        yield ex["text"], subset_of(ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="pools/pool_A.jsonl")
    ap.add_argument("--tokenizer", default="openai-community/gpt2-large")
    ap.add_argument("--cache", default=None,
                    help="otbli pools_gpt2-large_seed1234.pt (optional token check)")
    ap.add_argument("--max-docs", type=int, default=3000,
                    help="stream documents to read (A+B consumed ~450, padding "
                         "reaches ~600)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import datasets
    import transformers
    from transformers import AutoTokenizer

    recs = [json.loads(l)["text"] for l in open(a.pool, encoding="utf-8")
            if l.strip()]
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eos = tok.eos_token_id

    docs, subs = [], []
    buf, owner, blocks, block_owner = [], [], [], []
    for d_idx, (text, sub) in enumerate(stream(a.max_docs)):
        docs.append(text)
        subs.append(sub)
        if len(blocks) < N_SEL_BLOCKS and text:          # build_pools replay
            ids = tok(text, add_special_tokens=False).input_ids
            buf.extend(ids)
            buf.append(eos)
            owner.extend([d_idx] * (len(ids) + 1))
            while len(buf) >= BLOCK_LEN and len(blocks) < N_SEL_BLOCKS:
                blocks.append(buf[:BLOCK_LEN])
                block_owner.append(owner[:BLOCK_LEN])
                buf, owner = buf[BLOCK_LEN:], owner[BLOCK_LEN:]
    print(f"streamed {len(docs)} documents; replayed {len(blocks)} blocks")

    cache_check = None
    if a.cache:
        import torch
        sel = torch.load(a.cache, map_location="cpu", weights_only=True)["selection"]
        flat = sel.reshape(-1, sel.shape[-1]).tolist()
        same = sum(1 for x, y in zip(flat, blocks) if x == y)
        cache_check = dict(blocks_identical=same, blocks=len(flat))
        print(f"cache token check: {same}/{len(flat)} blocks identical")

    # ---- records 0..199: blocks -------------------------------------------
    decoded = tok.batch_decode(blocks, skip_special_tokens=True)
    norm_docs = [norm(t) for t in docs]
    tok_comp, dom_comp, doc_comp = Counter(), Counter(), Counter()
    how0 = Counter()
    matched_docs0 = set()
    for r in range(min(N_ORIG, len(recs))):
        if r < len(decoded) and decoded[r] == recs[r]:
            how0["exact"] += 1
            own = [o for o, t in zip(block_owner[r], blocks[r]) if t != eos]
            cnt = Counter(own)
            for d, n in cnt.items():
                tok_comp[subs[d]] += n
            dom_comp[subs[cnt.most_common(1)[0][0]]] += 1
            matched_docs0.update(cnt)
            continue
        nr = norm(recs[r])
        probe = nr[20:140] if len(nr) > 160 else nr       # skip a cut token at the edge
        hit = next((d for d, nd in enumerate(norm_docs) if probe and probe in nd), None)
        if hit is None:
            how0["unmatched"] += 1
        else:
            how0["normalized"] += 1
            dom_comp[subs[hit]] += 1
            matched_docs0.add(hit)
    for d in matched_docs0:
        doc_comp[subs[d]] += 1

    # ---- records 200..349: padding documents ------------------------------
    pos_of = defaultdict(list)
    for d, t in enumerate(docs):
        pos_of[t].append(d)
    npref = defaultdict(list)
    for d, nd in enumerate(norm_docs):
        npref[nd[:200]].append(d)
    pad_comp, how1, pad_pos = Counter(), Counter(), []
    for r in range(N_ORIG, len(recs)):
        cands = [d for d in pos_of.get(recs[r], []) if d >= PAD_SKIP]
        kind = "exact"
        if not cands:
            cands = [d for d in npref.get(norm(recs[r])[:200], []) if d >= PAD_SKIP]
            kind = "normalized"
        if not cands:
            how1["unmatched"] += 1
            continue
        how1[kind] += 1
        pad_comp[subs[cands[0]]] += 1
        pad_pos.append(cands[0])

    def shares(c):
        n = sum(c.values()) or 1
        return {k: round(v / n, 4) for k, v in c.most_common()}

    out = dict(
        pool=a.pool, n_records=len(recs), dataset=DATASET, split="train",
        shuffle=dict(seed=SEED, buffer_size=BUFFER), streamed_docs=len(docs),
        versions=dict(datasets=datasets.__version__,
                      transformers=transformers.__version__),
        cache_token_check=cache_check,
        records_0_199=dict(
            kind="1024-token blocks (selection split of the otbli cache)",
            matched=dict(how0), n=min(N_ORIG, len(recs)),
            by_tokens=dict(tok_comp.most_common()), by_tokens_share=shares(tok_comp),
            by_block_dominant_doc=dict(dom_comp.most_common()),
            by_distinct_docs=dict(doc_comp.most_common()),
            n_distinct_docs=len(matched_docs0),
            stream_positions=[min(matched_docs0), max(matched_docs0)] if matched_docs0 else None),
        records_200_349=dict(
            kind="whole documents (pad_pools.py)",
            matched=dict(how1), n=max(0, len(recs) - N_ORIG),
            by_doc=dict(pad_comp.most_common()), by_doc_share=shares(pad_comp),
            stream_positions=[min(pad_pos), max(pad_pos)] if pad_pos else None),
    )
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for key in ("records_0_199", "records_200_349"):
        s = out[key]
        print(f"{key}: matched {s['matched']} of {s['n']}")
        comp = s.get("by_tokens") or s.get("by_doc")
        tot = sum(comp.values()) or 1
        for k, v in list(comp.items())[:12]:
            print(f"    {k:28s} {v:8d}  {100 * v / tot:5.1f}%")
    print("->", a.out)


if __name__ == "__main__":
    main()
