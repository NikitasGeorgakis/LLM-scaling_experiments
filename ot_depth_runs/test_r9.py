#!/usr/bin/env python3
"""R9 tests on tiny random models (CPU, no downloads). Run before any GPU job:
    OMP_NUM_THREADS=2 python3 test_r9.py

  U1  r9_common.eval_gammas gives the records and per-batch differences of
      otdepth.eval_candidate (GPT-2, Llama); the captured update is G(h) - h
  U2  r9_perm.bary_diag(Z0=None) is otdepth.free_support_barycenter, and the
      candidate written from it is the production candidate (GPT-2, NeoX,
      Llama gauge-fixed)
  U3  order: Z0 = X_i and the exact barycenter do not depend on the numbering
      of the units; the production barycenter does (tiny random layers)
  U4  exact W2: the exact barycenter attains D^2/4
  U5  stable OT-DUS plans: float32 plan, marginals met, close to the released
      solver on a well-conditioned problem
  U6  half_next: projections are half of the next block's, norms unchanged
  E1  r9_perm.py reproduces a run_screen.py screen batch by batch
  E2  r9_r8pos6.py reproduces a run_screen_r8.py screen of otdus_released
  E3  r9_r1b_kl.py reproduces run_final_pool.py and a run_screen.py screen,
      and its first-batch KL and D_rep are those of the stored records
  E4  r9_pool_tokens.py: labels from a manifest and from a pool_A replay;
      token accounting equals otdepth.pack_pool
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import otdepth as od                      # noqa: E402
import r8_constructions as r8             # noqa: E402
import r9_common as rc                    # noqa: E402
import r9_perm as rp                      # noqa: E402
import r9_r8pos6 as r6                    # noqa: E402

DEV = "cpu"
TINY_BARY = dict(eta=0.05, rounds=3, sinkhorn_iters=20, cost_norm="mean")
VOCAB = 4000


# ---------------------------------------------------------------------------
# tiny models, tokenizer, pools
# ---------------------------------------------------------------------------

def _finish(m, seed):
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n or "ln_" in n or "layernorm" in n:
                p.mul_(1 + 0.1 * torch.randn_like(p))
    m.eval()
    m.config.use_cache = False
    return m


def tiny(arch, n_layers=5, seed=0):
    torch.manual_seed(seed)
    if arch == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel
        cfg = GPT2Config(vocab_size=VOCAB, n_positions=1024, n_embd=32,
                         n_layer=n_layers, n_head=4, bos_token_id=VOCAB - 1,
                         eos_token_id=VOCAB - 1)
        cfg._attn_implementation = "eager"
        return _finish(GPT2LMHeadModel(cfg), seed)
    if arch == "neox":
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        cfg = GPTNeoXConfig(vocab_size=VOCAB, hidden_size=32,
                            num_hidden_layers=n_layers, num_attention_heads=4,
                            intermediate_size=128, max_position_embeddings=1024,
                            rotary_pct=0.25, bos_token_id=VOCAB - 1,
                            eos_token_id=VOCAB - 1)
        cfg._attn_implementation = "eager"
        return _finish(GPTNeoXForCausalLM(cfg), seed)
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=n_layers, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=1024, tie_word_embeddings=True,
                      bos_token_id=VOCAB - 2, eos_token_id=VOCAB - 1)
    cfg._attn_implementation = "eager"
    return _finish(LlamaForCausalLM(cfg), seed)


def tokenizer_dir(d):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    vocab_map = {"[UNK]": 0}
    for k in range(VOCAB - 2):
        vocab_map[f"w{k}"] = k + 1
    vocab_map["<eos>"] = VOCAB - 1
    tk = Tokenizer(models.WordLevel(vocab=vocab_map, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.decoder = decoders.WordPiece(prefix="##", cleanup=False)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]",
                                  eos_token="<eos>")
    os.makedirs(d, exist_ok=True)
    tok.save_pretrained(d)
    return tok


def checkpoint(d, arch, n_layers=5):
    tokenizer_dir(d)
    m = tiny(arch, n_layers)
    m.config.eos_token_id = VOCAB - 1
    m.save_pretrained(d)
    return d


def write_pool(path, n_docs, seed, lo=30, hi=90, with_meta=False):
    rng = np.random.default_rng(seed)
    subsets = ["Pile-CC", "Github", "ArXiv", "PubMed Abstracts"]
    with open(path, "w") as f:
        for k in range(n_docs):
            n = int(rng.integers(lo, hi))
            words = rng.zipf(1.3, size=n) % (VOCAB - 2)
            rec = {"text": " ".join(f"w{w}" for w in words)}
            if with_meta:
                rec["meta"] = {"pile_set_name": subsets[int(rng.integers(4))]}
            f.write(json.dumps(rec) + "\n")


SMALL = ("--batch-seqs", "2", "--seq-len", "128")


def run_inprocess(module, argv, log):
    """Run a production script's main() in this process with otdepth's packing
    constants set to SMALL (the production scripts have no such option)."""
    import contextlib
    import importlib
    mod = importlib.import_module(module)
    saved = (od.BATCH_SEQS, od.SEQ_LEN, sys.argv)
    od.BATCH_SEQS, od.SEQ_LEN = int(SMALL[1]), int(SMALL[3])
    sys.argv = [module + ".py"] + argv
    try:
        with open(log, "w") as f, contextlib.redirect_stdout(f):
            mod.main()
    finally:
        od.BATCH_SEQS, od.SEQ_LEN, sys.argv = saved
    return open(log).read()


def run(cmd, log, cwd=HERE):
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(open(log).read()[-4000:])
        raise SystemExit(f"FAILED: {' '.join(cmd)}")
    return open(log).read()


# ---------------------------------------------------------------------------
# unit tests
# ---------------------------------------------------------------------------

def test_eval_equivalence():
    for arch in ("gpt2", "llama"):
        m = tiny(arch)
        g = torch.Generator().manual_seed(1)
        pool = torch.randint(0, VOCAB - 1, (3, 2, 64), generator=g)
        base, probes = od.base_pass(m, pool, DEV, 1)
        i = 1
        cand = (od.build_candidate(m, i, "barycenter", bary_kwargs=TINY_BARY)
                if arch == "gpt2" else r8.build_barycenter_gf(m, i, 0.5, TINY_BARY))
        gam = [0.1, 1.0]
        rec1, d1 = od.eval_candidate(m, pool, base, probes, i, cand, [0.0] + gam,
                                     DEV, 1)
        rec2, d2, delta = rc.eval_gammas(m, pool, base, probes, i, cand, gam, DEV,
                                         capture=(1.0, 0))
        for k, x in enumerate(gam):
            a_, b_ = rec1[f"{x}"], rec2[f"{x}"]
            assert all(a_[f] == b_[f] for f in ("loss", "dL_raw", "KL", "rep")), (a_, b_)
            assert np.array_equal(d1[k + 1], d2[k])
        upd = rc.capture_update(m, pool[0], i, cand, DEV, 1.0)
        assert torch.equal(upd, delta) and upd.shape[-1] == 32
    print("U1 eval_gammas == eval_candidate (records, per-batch differences, capture)")


def test_bary_twin():
    for arch in ("gpt2", "neox", "llama"):
        m = tiny(arch)
        a_ = od.arch_of(m)
        i = 2
        blocks = od.get_blocks(m)
        X1 = rp.descriptors(blocks[i], a_)
        X2 = rp.descriptors(blocks[i + 1], a_)
        Zp = od.free_support_barycenter(X1, X2, tau=0.5, **TINY_BARY)
        Zi, diag = rp.bary_diag(X1, X2, 0.5, **TINY_BARY)
        assert torch.equal(Zp, Zi)
        prod = rp.production_barycenter(m, i, a_, 0.5, TINY_BARY)
        twin = rp.candidate_from_Z(m, i, a_, Zi, 0.5)
        assert rc.state_hash(prod) == rc.state_hash(twin), arch
        assert diag["plan_i"]["col_marginal_maxdev"] < 1e-4
    print("U2 instrumented barycenter == production (GPT-2, NeoX, Llama gauge-fixed)")


def test_order():
    from scipy.optimize import linear_sum_assignment
    m = tiny("gpt2")
    a_ = "gpt2"
    i = 1
    blocks = od.get_blocks(m)
    X1 = rp.descriptors(blocks[i], a_)
    X2 = rp.descriptors(blocks[i + 1], a_)
    pi = torch.randperm(X1.shape[0], generator=torch.Generator().manual_seed(3))
    bary = dict(eta=0.05, rounds=25, sinkhorn_iters=80, cost_norm="mean")
    g = torch.Generator().manual_seed(2)
    batch = torch.randint(0, VOCAB - 1, (2, 64), generator=g)

    def upd(Z):
        return rc.capture_update(m, batch, i, rp.candidate_from_Z(m, i, a_, Z, 0.5),
                                 DEV, 1.0)

    def w2(A, B):
        return rp.lap_value(rp.cost64(A, B))

    Zp, _ = rp.bary_diag(X1, X2, 0.5, **bary)
    Zq, _ = rp.bary_diag(X1, X2[pi], 0.5, **bary)
    Zx, _ = rp.bary_diag(X1, X2, 0.5, **bary, Z0=X1)
    Zy, _ = rp.bary_diag(X1, X2[pi], 0.5, **bary, Z0=X1)
    s = od.hard_ot_match(X1, X2)
    Zh = 0.5 * X1 + 0.5 * X2[s]
    s2 = od.hard_ot_match(X1, X2[pi])
    Zh2 = 0.5 * X1 + 0.5 * X2[pi][s2]
    scale = float((Zp.double() ** 2).sum(1).mean())
    assert w2(Zx, Zy) / scale < 1e-6 and rc.rel_diff(upd(Zy), upd(Zx)) < 1e-4
    assert w2(Zh, Zh2) / scale < 1e-9 and rc.rel_diff(upd(Zh2), upd(Zh)) < 1e-5
    d_prod = rc.rel_diff(upd(Zq), upd(Zp))
    assert d_prod > 1e-2, d_prod
    print(f"U3 order: init X_i and exact barycenter invariant; production changes "
          f"the update by {d_prod:.2f} under relabelling")
    C = rp.cost64(X1, X2)
    r_, c_ = linear_sum_assignment(C)
    D2 = float(C[r_, c_].mean())
    obj = 0.5 * w2(Zh, X1) + 0.5 * w2(Zh, X2)
    assert abs(obj - D2 / 4) / (D2 / 4) < 1e-6, (obj, D2 / 4)
    print("U4 exact barycenter attains D^2/4")


def test_stable_plans():
    g = torch.Generator().manual_seed(5)
    W1 = torch.randn(24, 16, generator=g) * 0.3
    W2 = W1[torch.randperm(24, generator=g)] + 0.05 * torch.randn(24, 16, generator=g)
    T, d = r6.compute_ot_mapping_stable(W1, W2)
    assert T.dtype == torch.float32 and d["solver"].startswith("sinkhorn_log")
    assert abs(float(T.double().sum()) - 1) < 1e-5
    assert d["row_marginal_maxdev"] < 1e-4 and d["col_marginal_maxdev"] < 1e-4
    T0, _ = r8.compute_ot_mapping(W1, W2)
    assert float((T - T0).abs().max() / T0.abs().max()) < 1e-3
    m = tiny("llama")
    b = r8.R8Builder(m, 0.5, None, DEV)
    with r6.stable_plans():
        c = b.build(1, "otdus_released")
    assert all(p.get("solver", "").startswith("sinkhorn_log")
               for p in b.diag["1"]["plans"].values())
    assert r8.compute_ot_mapping is not r6.compute_ot_mapping_stable
    print("U5 stable plans: float32, marginals met, close to the released solver")


def test_half_next():
    m = tiny("llama")
    b = r8.R8Builder(m, 0.5, None, DEV)
    rel = b.build(2, "otdus_released")
    cand, same = r6.build_half_next(b, m, 2)
    nxt = od.get_blocks(m)[3].state_dict()
    sd = cand.state_dict()
    assert same
    for k in r6.PROJ:
        assert torch.equal(sd[k], 0.5 * nxt[k])
    for k in r6.NORMS:
        assert torch.equal(sd[k], rel.state_dict()[k])
    print("U6 half_next: projections = next/2, norms = otdus_released's")


# ---------------------------------------------------------------------------
# end-to-end tests
# ---------------------------------------------------------------------------

def test_e2e_perm(tmp):
    ck = checkpoint(os.path.join(tmp, "tiny_gpt2"), "gpt2")
    pool = os.path.join(tmp, "A.jsonl")
    write_pool(pool, 80, 1)
    ref = os.path.join(tmp, "ref_screen")
    run_inprocess("run_screen", ["--model-key", ck, "--construction",
                  "barycenter", "--pool", pool, "--n-batches", "3", "--grid",
                  "full", "--positions", "1,2", "--bary-rounds", "3",
                  "--bary-iters", "20", "--device", "cpu", "--skip-exact-check",
                  "--out", ref], os.path.join(tmp, "ref_screen.log"))
    out = os.path.join(tmp, "perm")
    run([sys.executable, "r9_perm.py", "--model-key", ck, "--positions", "1,2",
         *SMALL, "--pool", pool, "--n-batches", "3", "--ref-npz", f"{ref}/screen.npz",
         "--ref-summary", f"{ref}/summary.json", "--bary-rounds", "3",
         "--bary-iters", "20", "--lap-threads", "2", "--boot", "500",
         "--device", "cpu", "--out", out], os.path.join(tmp, "perm.log"))
    S = json.load(open(f"{out}/summary.json"))
    assert S["reference"]["L0"] == S["L0"]
    for i in ("1", "2"):
        P = S["positions"][i]
        assert P["instrumented_equals_production"]
        assert all(c["max_abs_diff"] == 0.0
                   for c in P["reproduces_reference"].values()), P["reproduces_reference"]
        assert abs(P["exact_objective"]["hard"]["rel_gap_to_D2_over_4"]) < 1e-6
        assert P["W2sq_between"]["init_x1_perm~init_x1"]["rel_to_mean_sq_norm"] < 1e-6
        assert P["W2sq_between"]["hard_perm~hard"]["rel_to_mean_sq_norm"] < 1e-9
        assert P["update_rel_diff_gamma1"]["hard_perm~hard"] < 1e-5
        assert set(P["records"]) == set(rp.VARIANTS_EVAL)
        assert P["ceff_source"].endswith("summary.json")
    z = np.load(f"{out}/diffs.npz")
    assert z["diffs_p1_prod"].shape == (4, 3)
    print("E1 r9_perm.py reproduces run_screen.py batch by batch; invariance "
          "checks pass")


def test_e2e_r8pos6(tmp):
    ck = checkpoint(os.path.join(tmp, "tiny_llama"), "llama", n_layers=6)
    pool = os.path.join(tmp, "L_sel.jsonl")
    write_pool(pool, 300, 4)
    plan = os.path.join(tmp, "PLAN.md")
    open(plan, "w").write("test plan\n")
    ref = os.path.join(tmp, "r8_sel_otdus")
    common = ["--model-key", ck, "--device", "cpu", "--batch-seqs", "2",
              "--seq-len", "64", "--n-batches", "4", "--pool", pool]
    run([sys.executable, "run_screen_r8.py", *common, "--pool-tag", "t",
         "--arms", "otdus_released,otdus_aligned", "--positions", "all",
         "--refine-top", "0", "--no-lock", "--plan", plan, "--out", ref],
        os.path.join(tmp, "r8_ref.log"))
    out = os.path.join(tmp, "r8pos6")
    run([sys.executable, "r9_r8pos6.py", *common, "--r8-dir", ref,
         "--repro-position", "2", "--stable-eval-positions", "2",
         "--stable-diag-positions", "0,2", "--half-positions", "all",
         "--boot", "500", "--out", out], os.path.join(tmp, "r8pos6.log"))
    S = json.load(open(f"{out}/summary.json"))
    R = S["reproduction"]
    assert R["state_identical"] and R["max_abs_diff_per_batch"] == 0.0, R
    assert S["L0"] == S["L0_r8"]
    assert set(S["stable"]) == {"0", "2"}
    assert "eval_released" in S["stable"]["2"] and "eval_aligned" in S["stable"]["2"]
    assert "eval_released" not in S["stable"]["0"]
    assert all(p["solver"].startswith("sinkhorn_log")
               for p in S["stable"]["0"]["plans"].values())
    H = S["half_next"]
    assert set(H) == {str(k) for k in range(5)}
    assert all(h["norms_equal_otdus_released"] and
               h["otdus_released_state_identical_r8"] for h in H.values())
    assert "half_next_summary" in S
    print("E2 r9_r8pos6.py reproduces run_screen_r8.py (state and per-batch); "
          "stable plans and half_next complete")


def test_e2e_r1b(tmp):
    ck = os.path.join(tmp, "tiny_gpt2")
    if not os.path.exists(ck):
        checkpoint(ck, "gpt2")
    pA = os.path.join(tmp, "A.jsonl")
    if not os.path.exists(pA):
        write_pool(pA, 80, 1)
    pC = os.path.join(tmp, "C.jsonl")
    write_pool(pC, 80, 7)
    model, _ = od.load_model(ck, None, "float32", DEV)
    cand = od.build_candidate(model, 2, "copy_next")
    lock = os.path.join(tmp, "locked", "copy_next.pt")
    od.save_locked(lock, ck, None, 2, "copy_next", 0.1, 0.5, 0, cand)
    fin = os.path.join(tmp, "final")
    run_inprocess("run_final_pool", ["--model-key", ck, "--pool", pC,
                  "--n-batches", "3", "--candidates", lock, "--boot", "500",
                  "--device", "cpu", "--out", fin], os.path.join(tmp, "final.log"))
    scr = os.path.join(tmp, "r1_A")
    run_inprocess("run_screen", ["--model-key", ck, "--construction",
                  "copy_next", "--pool", pA, "--n-batches", "3", "--grid", "full",
                  "--positions", "2", "--refine", "--refine-at", "2", "--device",
                  "cpu", "--skip-exact-check", "--out", scr],
                  os.path.join(tmp, "r1.log"))
    out = os.path.join(tmp, "r1b_kl")
    run([sys.executable, "r9_r1b_kl.py", "--model-key", ck, "--position", "2",
         *SMALL, "--pool", pC, "--n-batches", "3", "--gammas", "0.1", "--ceff", "0.02",
         "--ref-final", f"{fin}/final.json", "--locked", lock, "--boot", "500",
         "--tag", "C", "--device", "cpu", "--out", out],
        os.path.join(tmp, "r1b_C.log"))
    run([sys.executable, "r9_r1b_kl.py", "--model-key", ck, "--position", "2",
         *SMALL, "--pool", pA, "--n-batches", "3", "--gammas", "r1", "--ref-summary",
         f"{scr}/summary.json", "--ref-npz", f"{scr}/screen.npz", "--boot",
         "500", "--tag", "A", "--device", "cpu", "--out", out],
        os.path.join(tmp, "r1b_A.log"))
    C = json.load(open(f"{out}/C.json"))
    ck_ = C["checks"]
    assert ck_["final_base_losses_max_abs"] == 0.0
    assert ck_["final_candidate_losses_max_abs"] == 0.0
    assert ck_["final_KL_first_batch"]["stored"] == ck_["final_KL_first_batch"]["this_run"]
    assert ck_["final_rep_first_batch"]["stored"] == ck_["final_rep_first_batch"]["this_run"]
    assert C["locked"]["state_identical"]
    A = json.load(open(f"{out}/A.json"))
    assert len(A["gammas"]) == 16
    assert all(v == 0.0 for v in A["checks"]["screen_per_batch_max_abs"].values())
    for g, r in A["checks"]["summary_records"].items():
        assert r["KL_stored_1batch"] == r["KL_this_batch0"], g
        assert r["rep_stored_1batch"] == r["rep_this_batch0"], g
        assert abs(r["dL_stored"] - r["dL_this"]) < 1e-12, g
    R = A["rows"]["0.1"]
    assert R["J_ci"][0] <= R["J_all_batches"] <= R["J_ci"][1]
    print("E3 r9_r1b_kl.py reproduces run_final_pool.py and run_screen.py; "
          "first-batch KL and D_rep equal the stored ones")


def test_e2e_pool_tokens(tmp):
    import r9_pool_tokens as pt
    import pool_A_components as pa
    tk = os.path.join(tmp, "tok")
    tok = tokenizer_dir(tk)
    # ---- manifest pools ----
    src = os.path.join(tmp, "src.jsonl")
    write_pool(src, 90, 9, lo=300, hi=900, with_meta=True)
    lines = open(src).read().splitlines(True)
    short = json.dumps({"text": "w1 w2", "meta": {"pile_set_name": "X"}}) + "\n"
    open(src, "w").write("".join(lines[:20] + [short] + lines[20:]))   # skipped
    pdir = os.path.join(tmp, "pools")
    run([sys.executable, "make_pools.py", "--source", f"file:{src}",
         "--skip-docs", "5", "--pool", "C_final=30", "--pool", "D_sel=40",
         "--out", pdir], os.path.join(tmp, "make_pools.log"))
    lab = os.path.join(tmp, "labels.json")
    run([sys.executable, "r9_pool_tokens.py", "labels", "--manifest",
         f"{pdir}/manifest.json=C_final,D_sel", "--pool-a", "", "--out", lab],
        os.path.join(tmp, "labels.log"))
    L = json.load(open(lab))
    assert L["pools"]["C_final"]["reproduced"] and L["pools"]["D_sel"]["reproduced"]
    truth = [json.loads(x) for x in open(src)]
    truth = [t["meta"]["pile_set_name"] for t in truth[5:] if len(t["text"]) >= 200]
    assert L["pools"]["C_final"]["subsets"] == truth[:30]
    assert L["pools"]["D_sel"]["subsets"] == truth[30:70]
    # ---- pool_A replay on a synthetic stream ----
    rng = np.random.default_rng(11)
    docs = []
    for k in range(700):
        n = int(rng.integers(250, 500))
        docs.append((" ".join(f"w{w}" for w in rng.zipf(1.3, n) % (VOCAB - 2)),
                     ["Github", "FreeLaw", "Pile-CC"][k % 3]))

    def stream(max_docs):
        yield from docs[:max_docs]

    eos = tok.eos_token_id
    buf, blocks = [], []
    for text, _ in docs:
        buf += tok(text, add_special_tokens=False).input_ids + [eos]
        while len(buf) >= pa.BLOCK_LEN and len(blocks) < pa.N_SEL_BLOCKS:
            blocks.append(buf[:pa.BLOCK_LEN])
            buf = buf[pa.BLOCK_LEN:]
    recs = tok.batch_decode(blocks, skip_special_tokens=True)
    recs += [t for t, _ in docs[pa.PAD_SKIP:] if len(t) >= 200][:150]
    pA = os.path.join(tmp, "pool_A.jsonl")
    with open(pA, "w") as f:
        for r in recs:
            f.write(json.dumps({"text": r}) + "\n")
    LA = pt.labels_pool_a(pA, tk, 700, stream=stream)
    assert LA["matched"] == {"exact": 200, "exact_padding": 150}, LA["matched"]
    L["pool_A"] = LA
    json.dump(L, open(lab, "w"))
    # ---- tokens ----
    out = os.path.join(tmp, "pool_tokens")
    run([sys.executable, "r9_pool_tokens.py", "tokens", "--labels", lab,
         "--spec", f"pool_A:{pA}:2:gpt2,pythia",
         "--spec", f"C_final:{pdir}/C_final.jsonl:1:gpt2",
         "--spec", f"D_sel:{pdir}/D_sel.jsonl:2:gpt2",
         "--tokenizer", f"gpt2={tk}", "--tokenizer", f"pythia={tk}",
         "--out", out], os.path.join(tmp, "tokens.log"))
    R = {(r["pool"], r["tokenizer"]): r
         for r in json.load(open(f"{out}/pool_tokens.json"))["results"]}
    for (name, tkk), r in R.items():
        assert r["tokens"] == r["n_batches"] * 8 * 1024
        assert abs(sum(r["subset_share_tokens"].values()) - 1) < 1e-9
        assert len(r["batches"]) == r["n_batches"]
        assert sum(sum(n for _, n in b["doc_tokens"]) for b in r["batches"]) == r["tokens"]
    assert R[("pool_A", "pythia")]["approximate_attribution"]
    assert not R[("pool_A", "gpt2")]["approximate_attribution"]
    # the lines used are those otdepth.pack_pool reads
    need = 2 * 8 * 1024
    ids, n_lines = [], 0
    for line in open(f"{pdir}/D_sel.jsonl"):
        ids += tok(json.loads(line)["text"], add_special_tokens=False).input_ids + [eos]
        n_lines += 1
        if len(ids) >= need:
            break
    assert R[("D_sel", "gpt2")]["lines_used"] == n_lines
    od.pack_pool(f"{pdir}/D_sel.jsonl", tok, 2)            # same budget packs
    print("E4 r9_pool_tokens.py: labels reproduced (manifest and pool_A replay); "
          "token accounting matches pack_pool")


def main():
    torch.manual_seed(0)
    test_eval_equivalence()
    test_bary_twin()
    test_order()
    test_stable_plans()
    test_half_next()
    with tempfile.TemporaryDirectory() as tmp:
        test_e2e_perm(tmp)
        test_e2e_r8pos6(tmp)
        test_e2e_r1b(tmp)
        test_e2e_pool_tokens(tmp)
    print("ALL R9 TESTS PASSED")


if __name__ == "__main__":
    main()
