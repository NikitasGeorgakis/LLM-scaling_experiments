#!/usr/bin/env python3
"""Carve the R8 pools from one FineWeb-Edu dump (review/r8/PLAN.md, Section 3).

Rows are read in a fixed order -- the dump's parquet files in lexicographic
order, rows in file order -- at a pinned dataset revision. Documents shorter
than --min-chars characters are skipped; the rest fill the pools sequentially,
so the pools are disjoint by construction and reproducible from the manifest.

  python make_pools_r8.py --repo HuggingFaceFW/fineweb-edu \
      --dump CC-MAIN-2024-51 --revision main \
      --pool L_sel=1500 --pool L_conf=1500 --out pools_r8

The revision 'main' is resolved to a commit sha and recorded; re-running with
that sha reproduces the pools byte for byte (sha256 in the manifest).
Only the needed row groups are read (HfFileSystem); --download fetches whole
files instead. --local-parquet DIR reads local files (tests).
Run on the login node (network); nothing here needs a GPU or a token.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

COLUMNS = ["text", "id", "url", "dump", "language", "token_count", "score"]


def iter_rows(files, opener, batch_rows=512):
    import pyarrow.parquet as pq
    for fname in files:
        with opener(fname) as fh:
            pf = pq.ParquetFile(fh)
            cols = [c for c in COLUMNS if c in pf.schema_arrow.names]
            if "text" not in cols:
                raise RuntimeError(f"{fname}: no 'text' column")
            row = 0
            for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
                d = batch.to_pydict()
                for k in range(batch.num_rows):
                    yield fname, row, {c: d[c][k] for c in cols}
                    row += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--dump", default="CC-MAIN-2024-51")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--pool", action="append", required=True,
                    help="name=doc_count; repeatable; carved in the given order")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--out", default="pools_r8")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--local-parquet", default=None)
    a = ap.parse_args()

    specs = [(p.split("=")[0], int(p.split("=")[1])) for p in a.pool]
    os.makedirs(a.out, exist_ok=True)
    for name, _ in specs:
        if os.path.exists(os.path.join(a.out, f"{name}.jsonl")):
            sys.exit(f"{a.out}/{name}.jsonl exists; refusing to overwrite")

    if a.local_parquet:
        files = sorted(glob.glob(os.path.join(a.local_parquet, "*.parquet")))
        sha = "local"
        opener = lambda f: open(f, "rb")                       # noqa: E731
        shown = [os.path.basename(f) for f in files]
    else:
        from huggingface_hub import HfApi
        api = HfApi()
        info = api.dataset_info(a.repo, revision=a.revision)
        sha = info.sha
        prefix = f"data/{a.dump}/"
        try:
            files = sorted(e.path for e in api.list_repo_tree(
                a.repo, path_in_repo=prefix.rstrip("/"), repo_type="dataset",
                revision=sha) if e.path.endswith(".parquet"))
        except Exception:
            files = sorted(s.rfilename for s in (info.siblings or [])
                           if s.rfilename.startswith(prefix)
                           and s.rfilename.endswith(".parquet"))
        if not files:
            sys.exit(f"no parquet files under {prefix} at {a.repo}@{sha}")
        shown = files
        if a.download:
            from huggingface_hub import hf_hub_download

            def opener(f):
                return open(hf_hub_download(a.repo, f, repo_type="dataset",
                                            revision=sha), "rb")
        else:
            from huggingface_hub import HfFileSystem
            fs = HfFileSystem()

            def opener(f):
                return fs.open(f"datasets/{a.repo}@{sha}/{f}", "rb",
                               block_size=8 * 2**20)
    print(f"source {a.repo}@{sha} dump {a.dump}: {len(files)} files; "
          f"first {shown[0]}", flush=True)

    manifest = dict(repo=a.repo, dump=a.dump, revision_requested=a.revision,
                    revision=sha, min_chars=a.min_chars, order="files sorted "
                    "lexicographically, rows in file order", pools=[],
                    created_utc=datetime.now(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"),
                    script_sha256=hashlib.sha256(
                        open(__file__, "rb").read()).hexdigest())
    it = iter_rows(files, opener)
    gidx = -1
    skipped = 0
    for name, count in specs:
        path = os.path.join(a.out, f"{name}.jsonl")
        h = hashlib.sha256()
        taken, first, chars, dumps, used_files = 0, None, 0, set(), []
        with open(path, "w") as f:
            while taken < count:
                try:
                    fname, row, rec = next(it)
                except StopIteration:
                    sys.exit(f"source exhausted while filling {name}")
                gidx += 1
                text = rec.get("text") or ""
                if len(text) < a.min_chars:
                    skipped += 1
                    continue
                out = {"text": text, "id": rec.get("id"), "url": rec.get("url"),
                       "dump": rec.get("dump"), "source_file": fname,
                       "source_row": row}
                line = json.dumps(out, ensure_ascii=False) + "\n"
                f.write(line)
                h.update(line.encode("utf-8"))
                taken += 1
                chars += len(text)
                dumps.add(rec.get("dump"))
                if first is None:
                    first = (fname, row, gidx)
                if not used_files or used_files[-1] != fname:
                    used_files.append(fname)
        last = (fname, row, gidx)
        entry = dict(name=name, path=path, docs=taken,
                     first=dict(file=first[0], row=first[1], index=first[2]),
                     last=dict(file=last[0], row=last[1], index=last[2]),
                     files=used_files, mean_chars=chars / max(taken, 1),
                     dump_values=sorted(str(x) for x in dumps),
                     sha256=h.hexdigest())
        manifest["pools"].append(entry)
        print(f"pool {name}: {taken} docs, rows {first[2]}..{last[2]}, "
              f"dump {entry['dump_values']}, sha256={h.hexdigest()}",
              flush=True)
        if not a.local_parquet and entry["dump_values"] != [a.dump]:
            sys.exit(f"pool {name}: unexpected dump values "
                     f"{entry['dump_values']}")
    manifest["skipped_short"] = skipped
    mpath = os.path.join(a.out, "manifest.json")
    json.dump(manifest, open(mpath, "w"), indent=1)
    print(f"manifest -> {mpath}")


if __name__ == "__main__":
    main()
