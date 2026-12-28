#!/usr/bin/env python3
"""R11 preflight (review/r11/PLAN.md). Login node, no GPU, a few minutes.

    cd ~/ot_depth_runs && source r8_env.sh
    python3 r11_preflight.py            # checks only; exit code 1 if anything is missing
    python3 r11_preflight.py --fetch    # first downloads models that are missing from the cache

Checks, for the jobs of r11_jobs.txt:
  1. plan, code and pools have the hashes of review/r11/INPUTS.sha256 and
     INPUTS_otbli.sha256;
  2. the pinned revision of every model is in the cache, with tokenizer and
     weights (a scratch clean-up can delete the weight files); a training
     checkpoint is the branch stepN, and the commit it resolves to is printed;
  3. the selection pool gives 25 batches of 8x1024 tokens with the model's
     tokenizer, and the positions of every job exist in the model;
  4. scipy (exact matching) and otbli's GateConfig can be imported, and the
     constructions, gamma values and second stages of every job are valid;
  5. the output directories runs/r11/<tag> do not exist yet.
r11_submit.sh runs this first and submits nothing if it fails. The Hugging Face
token is read by huggingface_hub from HF_TOKEN_PATH; this script never reads
or prints it.
"""
import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
META_PATTERNS = ["config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json",
                 "vocab.json", "merges.txt", "tokenizer.model",
                 "added_tokens.json"]
N_SEL = 25


def read_jobs(only):
    rows = []
    for line in open(os.path.join(HERE, "r11_jobs.txt")):
        f = line.split()
        if not f or f[0].startswith("#"):
            continue
        if len(f) != 11:
            sys.exit(f"r11_jobs.txt: expected 11 fields, got {len(f)}: {line!r}")
        row = dict(zip(("tag", "model", "rev", "sel", "sel_tag", "L0", "arm",
                        "positions", "gammas", "minutes", "stage2"), f))
        if not only or row["tag"] in only:
            rows.append(row)
    if only and len(rows) != len(only):
        sys.exit(f"--only {','.join(only)}: unknown tag "
                 f"(have {[r['tag'] for r in rows]})")
    return rows


def n_blocks(repo, rev):
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(repo, revision=rev)
    return getattr(c, "num_hidden_layers", None) or getattr(c, "n_layer")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sums(listing, root, problems):
    n = 0
    for line in open(listing):
        if not line.strip() or line.startswith("#"):
            continue
        want, name = line.split(None, 1)
        path = os.path.join(root, name.strip())
        if not os.path.exists(path):
            problems.append(f"missing file: {path}")
        elif sha256(path) != want:
            problems.append(f"hash differs: {path}")
        n += 1
    return n


def weight_files(snap):
    names = sorted(os.listdir(snap))
    st = [n for n in names if n.endswith(".safetensors")]
    return st or [n for n in names if n.startswith("pytorch_model")
                  and n.endswith(".bin")]


def weight_patterns(api, repo, rev):
    files = api.list_repo_files(repo, revision=rev)
    if any(f.endswith(".safetensors") for f in files):
        return ["*.safetensors", "model.safetensors.index.json"]
    return ["pytorch_model*.bin", "pytorch_model.bin.index.json"]


def cached_ok(repo, rev):
    """(ok, message): the snapshot of `rev` with config and non-empty weights."""
    from huggingface_hub import snapshot_download
    try:
        snap = snapshot_download(repo, revision=rev, local_files_only=True)
    except Exception as e:                                  # noqa: BLE001
        return False, f"not in the cache ({type(e).__name__})"
    if not os.path.exists(os.path.join(snap, "config.json")):
        return False, "config.json missing"
    ws = weight_files(snap)
    if not ws:
        return False, "no weight file in the snapshot"
    size = 0
    for w in ws:
        p = os.path.join(snap, w)
        if not os.path.exists(p):                # broken link: the blob is gone
            return False, f"weight file {w} deleted from the cache"
        size += os.path.getsize(p)
    if size < 1 << 20:
        return False, "weight files are empty"
    return True, (f"{len(ws)} weight file(s), {size / 2**30:.2f} GiB, "
                  f"commit {os.path.basename(snap.rstrip(os.sep))[:12]}")


def fetch(rows):
    """Downloads the pinned revision of every model that is not complete in the
    cache: config, tokenizer and one weight format, as prefetch_latency.py."""
    import otdepth as od
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    for r in rows:
        repo = od.MODELS.get(r["model"], r["model"])
        if cached_ok(repo, r["rev"])[0]:
            continue
        pats = META_PATTERNS + weight_patterns(api, repo, r["rev"])
        snapshot_download(repo, revision=r["rev"], allow_patterns=pats)
        print(f"    fetched {repo}@{r['rev']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--fetch", action="store_true",
                    help="download models missing from the cache (needs network)")
    a = ap.parse_args()
    only = [s for s in a.only.split(",") if s]
    rows = read_jobs(only)
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set; run 'source r8_env.sh' first")
    os.chdir(HERE)
    if a.fetch:
        fetch(rows)
        # the checks then run in a new process, offline like the compute nodes
        argv = [x for x in sys.argv if x != "--fetch"]
        os.execv(sys.executable, [sys.executable] + argv)
    problems = []

    # ---- 1. hashes -----------------------------------------------------------
    n = check_sums("review/r11/INPUTS.sha256", HERE, problems)
    n2 = check_sums("review/r11/INPUTS_otbli.sha256",
                    os.path.expanduser("~/otbli"), problems)
    print(f"[1] hashes: {n} + {n2} files "
          + ("OK" if not problems else "PROBLEMS"), flush=True)

    # ---- 4. imports ------------------------------------------------------------
    import r10_constructions as r10   # the constructions of R10, unchanged
    for r in rows:
        if r["arm"] not in r10.ARMS:
            problems.append(f"{r['tag']}: unknown arm {r['arm']} (have {r10.ARMS})")
        try:
            float(r["L0"])
            if r["gammas"] != "full":
                gs = [float(x) for x in r["gammas"].split(",")]
                assert gs and all(0 < g <= 1 for g in gs)
        except Exception:                                   # noqa: BLE001
            problems.append(f"{r['tag']}: bad L0 or gamma list")
        if r["stage2"] != "-":
            try:
                k, extra, g2 = r["stage2"].split(":")
                assert int(k) >= 0
                gs = [float(x) for x in g2.split(",")]
                assert gs and all(0 < g <= 1 for g in gs)
                assert r["gammas"] != "full"
            except Exception:                               # noqa: BLE001
                problems.append(f"{r['tag']}: bad STAGE2 {r['stage2']!r} "
                                "(expected '-' or K:EXTRA:GAMMAS)")
    try:
        from scipy.optimize import linear_sum_assignment  # noqa: F401
        import otdepth as od
        cfg = od._paper_gate_config()
        print(f"[4] scipy and GateConfig OK (delta={cfg.delta:g}, "
              f"lam_eff={cfg.lam_eff:g}, eps_eff={cfg.eps_eff:g})", flush=True)
    except Exception as e:                                  # noqa: BLE001
        problems.append(f"import failed: {type(e).__name__}: {e}")
        import otdepth as od

    # ---- 2. models -------------------------------------------------------------
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    if os.path.exists("review/r8/r8_manifest.json"):
        import json
        r8_rev = json.load(open("review/r8/r8_manifest.json"))["revision"]
        for r in rows:
            if "Llama" in r["model"] and r["rev"] != r8_rev:
                problems.append(f"{r['tag']}: revision differs from R8's "
                                f"({r8_rev[:7]})")
    checked = {}
    for r in rows:
        repo = od.MODELS.get(r["model"], r["model"])
        key = (repo, r["rev"], r["sel"])
        if key not in checked:
            ok, msg = cached_ok(repo, r["rev"])
            print(f"[2] {repo}@{r['rev'][:12]}: {'ok' if ok else 'MISSING'} ({msg})",
                  flush=True)
            nb = None
            if ok:
                # ---- 3. pool -----------------------------------------------------
                try:
                    tok = AutoTokenizer.from_pretrained(repo, revision=r["rev"])
                    t = od.pack_pool(r["sel"], tok, N_SEL)
                    nb = n_blocks(repo, r["rev"])
                    print(f"[3] {repo}@{r['rev'][:12]}: {r['sel']} {tuple(t.shape)} tokens OK, "
                          f"{nb} blocks", flush=True)
                except Exception as e:                      # noqa: BLE001
                    ok, msg = False, f"tokenizer or pool: {type(e).__name__}: {e}"
            checked[key] = (ok, msg, nb)
        ok, msg, nb = checked[key]
        if not ok:
            problems.append(f"{r['tag']}: {msg}; a missing model is downloaded "
                            "with 'python3 r11_preflight.py --fetch'")
            continue
        if r["positions"] != "all":
            try:
                pos = [int(x) for x in r["positions"].split(",")]
                assert pos and all(0 <= i < nb - 1 for i in pos)
            except Exception:                               # noqa: BLE001
                problems.append(f"{r['tag']}: positions outside 0..{nb - 2}")
        if r["stage2"] != "-":
            try:
                extra = r["stage2"].split(":")[1]
                pos = [] if extra in ("", "-") else [int(x) for x in extra.split(",")]
                assert all(0 <= i < nb - 1 for i in pos)
            except Exception:                               # noqa: BLE001
                problems.append(f"{r['tag']}: stage-2 positions outside 0..{nb - 2}")
        # ---- 5. outputs --------------------------------------------------------
        out = os.path.join("runs", "r11", r["tag"] + a.suffix)
        if os.path.exists(out):
            problems.append(f"{out} exists; nothing is overwritten (rename it "
                            "or set R11_SUFFIX)")

    if problems:
        print("\nPREFLIGHT FAILED:")
        for p in problems:
            print("  - " + p)
        sys.exit(1)
    print(f"\nPREFLIGHT OK: {len(rows)} jobs")


if __name__ == "__main__":
    main()
