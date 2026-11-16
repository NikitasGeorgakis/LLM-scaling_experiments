"""(a) Does original pool_A/pool_B equal the decoded selection/confirmation split of the
otbli cache? (b) Replicate otdepth.pack_pool (doc order, EOS after each doc, stop once
need tokens reached) with the gpt2-large tokenizer: how many records do 25 selection
batches of pool_A and 40 confirmation batches of pool_B consume? Read-only, CPU only.

usage: python -I packcheck.py <pools_gpt2-large_seed1234.pt> <pool_A.jsonl> <pool_B.jsonl>
"""
import json, sys
import torch
from transformers import AutoTokenizer

BATCH_SEQS, SEQ_LEN = 8, 1024  # otdepth.py lines 48-49
cache, pa, pb = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained("openai-community/gpt2-large")
eos = tok.eos_token_id


def records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l)["text"] for l in f if l.strip()]


A, B = records(pa), records(pb)

# (a) decode the cache exactly as export_pools_jsonl.write_jsonl does
blob = torch.load(cache, map_location="cpu", weights_only=True)
print("cache keys:", sorted(blob), "| dataset:", blob.get("dataset"), "| seed:", blob.get("seed"))
for name, key, recs in (("pool_A", "selection", A), ("pool_B", "confirmation", B)):
    T = blob[key]
    flat = T.reshape(-1, T.shape[-1])
    dec = [t for t in tok.batch_decode(flat, skip_special_tokens=True) if t.strip()]
    n = len(dec)
    same = sum(1 for x, y in zip(dec, recs[:n]) if x == y)
    first_diff = next((i for i, (x, y) in enumerate(zip(dec, recs[:n])) if x != y), None)
    print(f"(a) {key}: shape={tuple(T.shape)} decoded_nonempty={n} | "
          f"{name}[0:{n}] identical={same}/{n} first_diff={first_diff}")

# (b) pack_pool replica
for name, recs, nb, orig in (("pool_A", A, 25, 200), ("pool_B", B, 40, 320)):
    need = nb * BATCH_SEQS * SEQ_LEN
    ids, used, last = [], 0, None
    for i, text in enumerate(recs):
        ids.extend(tok(text, add_special_tokens=False).input_ids)
        ids.append(eos)
        used, last = i + 1, i
        if len(ids) >= need:
            break
    tot_orig = sum(len(tok(t, add_special_tokens=False).input_ids) + 1 for t in recs[:orig])
    print(f"(b) {name}: {nb} batches need {need} tokens; consumed records 0..{last} "
          f"({used} records, {len(ids)} tokens before truncation); "
          f"original part [0,{orig}) = {tot_orig} tokens incl. EOS; "
          f"padding records used: {max(0, used - orig)} "
          f"(indices {orig}..{last} )" if used > orig else
          f"(b) {name}: {nb} batches need {need}; consumed {used} records (0..{last}); "
          f"original part = {tot_orig} tokens; padding NOT reached")
    # chars-based sanity
    print(f"    chars in records 0..{last}: {sum(len(t) for t in recs[:used])}")
