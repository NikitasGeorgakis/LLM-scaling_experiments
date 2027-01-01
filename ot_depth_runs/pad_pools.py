#!/usr/bin/env python3
import argparse
import json


def stream_docs(source, skip, take, min_chars=200, *, return_stop=False):
    """Optionally report the exclusive stream offset, counting rejected records."""
    import sys, os
    sys.path.insert(0, os.path.expanduser("~/otbli"))
    from otbli.data import _doc_stream
    n, out = 0, []
    for text in _doc_stream(source, seed=1234):
        if n < skip:
            n += 1
            continue
        if len(text) >= min_chars:
            out.append(text)
        n += 1
        if len(out) >= take:
            break
    return (out, n) if return_stop else out


def append_jsonl(path, texts):
    with open(path, "a") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-a", default="pools/pool_A.jsonl")
    ap.add_argument("--pool-b", default="pools/pool_B.jsonl")
    ap.add_argument("--already-consumed", type=int, required=True)
    ap.add_argument("--extra-a", type=int, default=150)
    ap.add_argument("--extra-b", type=int, default=150)
    ap.add_argument("--dataset", default="monology/pile-uncopyrighted")
    args = ap.parse_args()

    start = args.already_consumed
    docs_a, stop_a = stream_docs(args.dataset, start, args.extra_a, return_stop=True)
    append_jsonl(args.pool_a, docs_a)
    print(f"pool_A: +{len(docs_a)} docs (stream positions [{start}, {stop_a}))")

    # Historical B starts at the nominal offset even when A skipped records.
    start2 = start + args.extra_a
    docs_b, stop_b = stream_docs(args.dataset, start2, args.extra_b, return_stop=True)
    append_jsonl(args.pool_b, docs_b)
    print(f"pool_B: +{len(docs_b)} docs (stream positions [{start2}, {stop_b}))")

    print(f"first position beyond both scans in the shuffled stream: {max(stop_a, stop_b)}")


if __name__ == "__main__":
    main()
