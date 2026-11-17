#!/usr/bin/env python3
"""Prefetch every model/revision used by the R2-R5 batch scripts into HF_HOME.

Run on the Kuma login node (network access) BEFORE submitting:

    source $HOME/venvs/otbli/bin/activate
    export HF_HOME=/scratch/georgaki/hf_cache
    cd ~/ot_depth_runs && python3 prefetch_r2.py            # download
    python3 prefetch_r2.py --dry-run                         # list only
    python3 prefetch_r2.py --verify                          # offline check

The (model, revision) pairs are parsed from the batch scripts listed in
SBATCH themselves (every run_screen.py / measure_latency.py /
run_final_pool.py command), so this list cannot drift from what the jobs will load. Per pair it
downloads config, tokenizer and ONE weight format (safetensors if the
revision has it, otherwise pytorch_model*.bin), skipping TF/Flax/ONNX files.
Already-cached files are not downloaded again.
"""
import argparse
import os
import shlex
import sys

SBATCH = ("r2_gpt2.sbatch", "r2_pythia.sbatch", "r2_prereg.sbatch",
          "r3_prereg.sbatch", "r4_prereg.sbatch", "r4_e2_small.sbatch",
          "r4_e2_28b.sbatch", "r5_e1.sbatch")

# keep in sync with otdepth.MODELS (copied so that this script needs no torch)
MODELS = {
    "gpt2-large": "openai-community/gpt2-large",
    "tinyllama": "TinyLlama/TinyLlama_v1.1",
    "mistral-7b": "mistralai/Mistral-7B-v0.1",
    "pythia-410m": "EleutherAI/pythia-410m",
    "pythia-1b": "EleutherAI/pythia-1b",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
    "pythia-2.8b": "EleutherAI/pythia-2.8b",
}
META_PATTERNS = ["config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json",
                 "vocab.json", "merges.txt", "tokenizer.model",
                 "added_tokens.json"]


def needed_pairs(here):
    pairs = set()
    for f in SBATCH:
        txt = open(os.path.join(here, f)).read().replace("\\\n", " ")
        for line in txt.splitlines():
            line = line.strip()
            if not line.startswith("python3 ") or not (
                    "run_screen.py" in line or "measure_latency.py" in line
                    or "run_final_pool.py" in line):
                continue
            tok = shlex.split(line)
            key = tok[tok.index("--model-key") + 1]
            rev = tok[tok.index("--revision") + 1] if "--revision" in tok else None
            pairs.add((MODELS.get(key, key), rev or "main"))
    return sorted(pairs)


def weight_patterns(api, repo, rev):
    files = api.list_repo_files(repo, revision=rev)
    if any(f.endswith(".safetensors") for f in files):
        return ["*.safetensors", "model.safetensors.index.json"]
    return ["pytorch_model*.bin", "pytorch_model.bin.index.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="offline: load config + tokenizer of every pair from "
                         "the cache (no weights, no network)")
    a = ap.parse_args()
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set; export HF_HOME=/scratch/georgaki/hf_cache "
                 "(the value the R2 sbatch files use)")
    here = os.path.dirname(os.path.abspath(__file__))
    pairs = needed_pairs(here)
    print(f"HF_HOME={os.environ['HF_HOME']}  {len(pairs)} model/revision pairs:")
    for repo, rev in pairs:
        print(f"  {repo}@{rev}")
    if a.dry_run:
        return

    if a.verify:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import AutoConfig, AutoTokenizer
        bad = 0
        for repo, rev in pairs:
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
    for repo, rev in pairs:
        pats = META_PATTERNS + weight_patterns(api, repo, rev)
        path = snapshot_download(repo, revision=rev, allow_patterns=pats)
        print(f"  cached  {repo}@{rev} -> {path}")
    print("done; check with: python3 prefetch_r2.py --verify")


if __name__ == "__main__":
    main()
