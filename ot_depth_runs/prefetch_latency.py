#!/usr/bin/env python3
"""Prefetch the three models of latency_extra.sbatch into HF_HOME.

Run on the HPC login node (network access) BEFORE submitting the job:

    cd ~/ot_depth_runs && source r8_env.sh
    python3 prefetch_latency.py --dry-run     # list only
    python3 prefetch_latency.py               # download what is missing
    python3 prefetch_latency.py --verify      # offline check of the cache

Per model it downloads config, tokenizer and ONE weight format (safetensors if
the revision has it, otherwise pytorch_model*.bin), exactly as prefetch_r2.py
does; already-cached files are not downloaded again. Llama-3.2-1B is gated:
huggingface_hub reads the token from HF_TOKEN_PATH (set by r8_env.sh). The
token is never printed, and this script never reads it itself.
"""
import argparse
import os
import sys

PAIRS = [
    ("EleutherAI/pythia-1b", "main"),
    ("EleutherAI/pythia-2.8b", "main"),
    ("meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08"),
]
# same lists as prefetch_r2.py
META_PATTERNS = ["config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json",
                 "vocab.json", "merges.txt", "tokenizer.model",
                 "added_tokens.json"]


def weight_patterns(api, repo, rev):
    files = api.list_repo_files(repo, revision=rev)
    if any(f.endswith(".safetensors") for f in files):
        return ["*.safetensors", "model.safetensors.index.json"]
    return ["pytorch_model*.bin", "pytorch_model.bin.index.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="offline: load config + tokenizer of every model from "
                         "the cache (no weights, no network)")
    a = ap.parse_args()
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set; run 'source r8_env.sh' first")
    print(f"HF_HOME={os.environ['HF_HOME']}  {len(PAIRS)} model/revision pairs:")
    for repo, rev in PAIRS:
        print(f"  {repo}@{rev}")
    if a.dry_run:
        return

    if a.verify:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import AutoConfig, AutoTokenizer
        bad = 0
        for repo, rev in PAIRS:
            try:
                AutoConfig.from_pretrained(repo, revision=rev)
                AutoTokenizer.from_pretrained(repo, revision=rev)
                print(f"  ok      {repo}@{rev}")
            except Exception as e:                      # noqa: BLE001
                bad += 1
                print(f"  MISSING {repo}@{rev}: {type(e).__name__}: {e}")
        sys.exit(1 if bad else 0)

    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    for repo, rev in PAIRS:
        pats = META_PATTERNS + weight_patterns(api, repo, rev)
        path = snapshot_download(repo, revision=rev, allow_patterns=pats)
        print(f"  cached  {repo}@{rev} -> {path}")
    print("done; check with: python3 prefetch_latency.py --verify")


if __name__ == "__main__":
    main()
