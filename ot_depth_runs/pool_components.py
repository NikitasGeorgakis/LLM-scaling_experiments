#!/usr/bin/env python3
"""Composition of each pool by Pile subset (meta.pile_set_name), for documentation.

Pool files store only {"text": ...}, so the metadata is recovered by re-streaming
each source exactly as make_pools.py consumed it (same source, data_files,
skip_docs, min_chars and source_index ranges from the manifest). The rebuilt
pool lines are hashed and must match the manifest's sha256 (and the pool file
on disk, if present); a pool whose hash does not match is reported and its
composition is not trusted.

usage:
    python3 pool_components.py --manifest pools_heldout/manifest.json \
        --out pools_heldout/components.json
    python3 pool_components.py --manifest pools/manifest.json \
        --out review/r3/components_pools.json

Sources without meta.pile_set_name (e.g. OpenWebText) are listed as "n/a".
pool_A / pool_B are not in any manifest (decoded token blocks from a shuffled
stream) and are out of scope.
"""
import argparse
import hashlib
import json
import os
from collections import Counter


def iter_examples(source, data_files=None):
    """Same streams as make_pools.iter_docs, but yields (text, subset)."""
    if source.startswith("file:"):
        path = source[5:]
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                if path.endswith(".jsonl"):
                    ex = json.loads(line)
                    yield ex["text"], _subset(ex)
                else:
                    yield line.rstrip("\n"), None
        return
    if not source.startswith("hf:"):
        raise ValueError("source must start with file: or hf:")
    parts = source[3:].split(":")
    name, split = parts[0], (parts[1] if len(parts) > 1 else "train")
    field = parts[2] if len(parts) > 2 else "text"
    from datasets import load_dataset
    if data_files:
        ds = load_dataset(name, data_files={split: data_files}, split=split,
                          streaming=True)
    else:
        ds = load_dataset(name, split=split, streaming=True)
    for ex in ds:
        yield ex[field], _subset(ex)


def _subset(ex):
    meta = ex.get("meta")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError:
            return None
    if isinstance(meta, dict):
        return meta.get("pile_set_name")
    return None


def _runs(manifest):
    """Unique build runs (latest is normally also the last history entry)."""
    runs, seen = [], set()
    for r in manifest.get("history", []) + [manifest.get("latest", {})]:
        if not r or not r.get("pools"):
            continue
        key = (r["source"], tuple(r.get("data_files") or ()), r["skip_docs"],
               tuple((p["name"], p["sha256"]) for p in r["pools"]))
        if key not in seen:
            seen.add(key)
            runs.append(r)
    return runs


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=".",
                    help="directory the manifest's pool paths are relative to")
    ap.add_argument("--only", default=None,
                    help="comma list of pool names to document (default: all); "
                         "runs with none of them are not streamed")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    manifest = json.load(open(a.manifest))
    results = []
    for run in _runs(manifest):
        pools = sorted((p for p in run["pools"] if only is None or p["name"] in only),
                       key=lambda p: p["source_index_start"])
        if not pools:
            continue
        end = max(p["source_index_end"] for p in pools)
        state = {p["name"]: dict(h=hashlib.sha256(), n=0, comp=Counter())
                 for p in pools}
        for idx, (text, subset) in enumerate(
                iter_examples(run["source"], run.get("data_files"))):
            if idx >= end:
                break
            for p in pools:
                if p["source_index_start"] <= idx < p["source_index_end"]:
                    if len(text) >= run["min_chars"]:
                        s = state[p["name"]]
                        s["h"].update((json.dumps({"text": text}) + "\n").encode())
                        s["n"] += 1
                        s["comp"][subset if subset is not None else "n/a"] += 1
                    break
        for p in pools:
            s = state[p["name"]]
            sha = s["h"].hexdigest()
            disk = os.path.join(a.root, p["path"])
            disk_sha = sha256_file(disk) if os.path.exists(disk) else None
            ok = sha == p["sha256"] and s["n"] == p["docs"] and (
                disk_sha is None or disk_sha == p["sha256"])
            n = max(s["n"], 1)
            res = dict(pool=p["name"], path=p["path"], source=run["source"],
                       data_files=run.get("data_files"),
                       docs=s["n"], docs_manifest=p["docs"],
                       sha256_manifest=p["sha256"], sha256_rebuilt=sha,
                       sha256_disk=disk_sha, reproduced=ok,
                       components=dict(s["comp"].most_common()),
                       shares={k: round(v / n, 4)
                               for k, v in s["comp"].most_common()})
            results.append(res)
            print(f"{p['name']:14s} docs={s['n']:5d} reproduced={ok}")
            for k, v in s["comp"].most_common():
                print(f"    {k:28s} {v:5d}  {100 * v / n:5.1f}%")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(manifest=a.manifest, pools=results), f, indent=1)
    print("->", a.out)
    if not all(r["reproduced"] for r in results):
        raise SystemExit("some pools were not reproduced exactly; see 'reproduced'")


if __name__ == "__main__":
    main()
