#!/usr/bin/env python3
"""Download and pin meta-llama/Llama-3.2-1B for R8 (login node only).

  python prefetch_r8.py --check-only       # is gated access granted? (no download)
  python prefetch_r8.py                    # download, verify, write the manifest

The token is read by huggingface_hub from HF_TOKEN_PATH (set in r8_env.sh to
~/.cache/huggingface/token). This script never prints or stores the token.
'main' is resolved to a commit sha; the jobs load exactly that snapshot with
HF_HUB_OFFLINE=1, so compute nodes never contact the Hub.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

FILES = ["config.json", "generation_config.json", "model.safetensors",
         "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
EXPECTED = dict(model_type="llama", num_hidden_layers=16, hidden_size=2048,
                intermediate_size=8192, num_attention_heads=32,
                num_key_value_heads=8, vocab_size=128256,
                tie_word_embeddings=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--manifest", default="review/r8/r8_manifest.json")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    try:
        info = api.model_info(a.repo, revision=a.revision, files_metadata=True)
        # model_info works for gated repos without access; probe a file too
        from huggingface_hub import hf_hub_download
        hf_hub_download(a.repo, "config.json", revision=info.sha)
    except Exception as e:                       # GatedRepoError, 401, 403, ...
        name = type(e).__name__
        print(f"NO ACCESS to {a.repo}: {name}. Accept the Llama 3.2 licence on "
              f"the model page with your HF account, wait for approval, then "
              f"log in on this machine (RUNBOOK step 2).", file=sys.stderr)
        sys.exit(2)
    sha = info.sha
    lfs = {}
    for s in info.siblings:
        meta = getattr(s, "lfs", None)
        if meta:
            lfs[s.rfilename] = (meta.get("sha256") if isinstance(meta, dict)
                                else getattr(meta, "sha256", None))
    print(f"access OK: {a.repo} {a.revision} -> {sha}")
    if a.check_only:
        return

    path = snapshot_download(a.repo, revision=sha, allow_patterns=FILES)
    files = {}
    for fn in FILES:
        p = os.path.join(path, fn)
        if not os.path.exists(p):
            sys.exit(f"missing {fn} in snapshot")
        files[fn] = dict(size=os.path.getsize(p), sha256=sha256(p))
    ref = lfs.get("model.safetensors")
    if ref is None or files["model.safetensors"]["sha256"] != ref:
        sys.exit("model.safetensors sha256 does not match the Hub's LFS hash")
    print(f"model.safetensors sha256 OK ({ref[:16]}...)")

    from transformers import AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(path)
    got = {k: getattr(cfg, k, None) for k in EXPECTED}
    if got != EXPECTED:
        sys.exit(f"unexpected config: {got}")
    tok = AutoTokenizer.from_pretrained(path)
    if tok.eos_token_id != 128001:
        sys.exit(f"unexpected eos id {tok.eos_token_id}")

    man = dict(repo=a.repo, revision_requested=a.revision, revision=sha,
               files=files, config=got, eos_token_id=tok.eos_token_id,
               bos_token_id=tok.bos_token_id,
               licence="Llama 3.2 Community License (gated; accepted by the "
                       "account owner on the Hub)",
               hf_home=os.environ.get("HF_HOME"),
               created_utc=datetime.now(timezone.utc).strftime(
                   "%Y-%m-%dT%H:%M:%SZ"))
    os.makedirs(os.path.dirname(a.manifest) or ".", exist_ok=True)
    json.dump(man, open(a.manifest, "w"), indent=1)
    print(f"pinned {a.repo}@{sha}; manifest -> {a.manifest}")


if __name__ == "__main__":
    main()
