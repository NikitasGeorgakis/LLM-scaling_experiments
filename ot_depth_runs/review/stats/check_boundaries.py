"""Appendix C.2: inspect document attribution across four-batch blocks.

Usage: python3 check_boundaries.py PATH_TO_OT_DEPTH_RUNS
Uses only the Python standard library and the recorded per-batch token counts.
A crossing means that the two batches immediately adjacent to a boundary
contain tokens attributed to the same document ID. This is a property of the
recorded input, not a test of dependence or a claim about unseen text.
"""

import argparse
from collections import Counter
import json
from pathlib import Path


BATCH_TOKENS = 8 * 1024
BLOCK_BATCHES = 4
N_BLOCKS = 10


def verify(records, pool, tokenizer):
    matches = [r for r in records if (r["pool"], r["tokenizer"]) == (pool, tokenizer)]
    if len(matches) != 1:
        raise ValueError(f"{pool}: expected exactly one record for {tokenizer}")
    record = matches[0]
    if record.get("approximate_attribution", False):
        raise ValueError(f"{pool}: attribution is marked approximate")
    batches = record["batches"]
    if len(batches) != N_BLOCKS * BLOCK_BATCHES:
        raise ValueError(f"{pool}: unexpected number of batches")

    totals = Counter()
    ids = []
    for i, batch in enumerate(batches):
        pairs = batch["doc_tokens"]
        counts = dict(pairs)
        if (batch["batch"] != i or len(pairs) != len(counts)
                or not all(isinstance(d, str) and d and type(n) is int and n > 0
                           for d, n in counts.items())
                or sum(counts.values()) != BATCH_TOKENS):
            raise ValueError(f"{pool}: invalid token attribution at batch {i}")
        totals.update(counts)
        ids.append(set(counts))
    if totals.total() != record["tokens"] or len(totals) != record["documents"]:
        raise ValueError(f"{pool}: inconsistent token or document count")

    block_tokens = BATCH_TOKENS * BLOCK_BATCHES
    longest = max(totals.values())
    if longest >= block_tokens:
        raise ValueError(f"{pool}: some document contributes at least one block of tokens")
    shared = [len(ids[j - 1] & ids[j]) for j in range(BLOCK_BATCHES, len(ids), BLOCK_BATCHES)]
    crossings = sum(n > 0 for n in shared)
    print(f"{pool}, {tokenizer}: largest observed document contribution "
          f"{longest:,} < {block_tokens:,} tokens per block. "
          f"Boundaries crossed: {crossings}/{len(shared)}. Shared ID counts: {shared}")
    if crossings != N_BLOCKS - 1:
        raise ValueError(f"{pool}: at least one boundary has no crossing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ot_depth_runs", type=Path)
    path = parser.parse_args().ot_depth_runs / "runs/r9/pool_tokens/pool_tokens.json"
    records = json.loads(path.read_text(encoding="utf-8"))["results"]
    verify(records, "C_final", "gpt2")
    verify(records, "L_conf", "llama")


if __name__ == "__main__":
    main()
