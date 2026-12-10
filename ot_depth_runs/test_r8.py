#!/usr/bin/env python3
"""R8 tests on tiny random Llama models (CPU, no downloads, a few minutes).
Run before any GPU job:   python test_r8.py

  P1  port fidelity: otdus_fuse(variant="released") on CPU equals the verbatim
      released average_weight_ot (third_party/OpT-DeUS) tensor for tensor
  P2  released alignment = (1/n) x barycentric alignment when Sinkhorn converged
  P3  barycentric_projection: column-stochastic; zero-mass column -> identity
  V1  gamma = 0 bit-exact, every arm, every position
  V2  otdus_zero at gamma = 1 bit-identical to the base model, every position
  V3  block list and config.num_hidden_layers restored
  V4  gauge fix function-preserving; descriptors equal otbli's mlp_atoms
  D   rebuilt candidates have identical state hashes (determinism)
  POOL make_pools_r8.py on local parquet files (order, skipping, disjointness)
  E2E run_screen_r8 -> r8_oos -> r8_preflight -> review/r8/analyze_r8.py
  J   the J-retained branch (forced in-test): refine, J lock, confirmation
"""
import copy
import importlib.util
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

torch.manual_seed(0)
DEV = "cpu"
TINY_BARY = dict(eta=0.05, rounds=3, sinkhorn_iters=20, cost_norm="mean")


def tiny_llama(n_layers=5, vocab=101, hidden=32, inter=64, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=hidden,
                      intermediate_size=inter, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=256, tie_word_embeddings=True,
                      bos_token_id=vocab - 2, eos_token_id=vocab - 1)
    cfg._attn_implementation = "eager"
    m = LlamaForCausalLM(cfg)
    with torch.no_grad():       # break the init symmetry of the norm weights
        for n, p in m.named_parameters():
            if "norm" in n:
                p.mul_(1 + 0.1 * torch.randn_like(p))
    m.eval()
    m.config.use_cache = False
    return m


def load_reference():
    path = os.path.join(HERE, "third_party", "OpT-DeUS", "ot_dus_reference.py")
    spec = importlib.util.spec_from_file_location("ot_dus_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def otbli_available():
    for root in (os.path.expanduser("~/otbli"),
                 os.path.join(HERE, "..", "otbli")):
        if os.path.exists(os.path.join(root, "otbli", "config.py")):
            return os.path.abspath(root)
    return None


def test_port_fidelity(model):
    ref = load_reference()
    blocks = od.get_blocks(model)
    for i in range(len(blocks) - 1):
        want = ref.average_weight_ot(i, i + 1, model)
        got = r8.otdus_fuse(blocks[i].state_dict(), blocks[i + 1].state_dict(),
                            "released", {}, device="cpu")
        assert set(want) == set(got) == set(r8.LLAMA_LAYER_KEYS), set(want)
        for k in want:
            assert torch.equal(want[k], got[k]), f"P1: {k} differs at i={i}"
    print("P1 port == released average_weight_ot (torch.equal, all keys, "
          f"{len(blocks)-1} positions)")


def test_one_over_n(model):
    blocks = od.get_blocks(model)
    W1 = blocks[1].state_dict()["self_attn.q_proj.weight"].float()
    W2 = blocks[2].state_dict()["self_attn.q_proj.weight"].float()
    T, d = r8.compute_ot_mapping(W1, W2)
    assert not d["numerical_error_break"], d
    B, nb = r8.barycentric_projection(T)
    assert nb == 0
    assert torch.allclose(B.sum(0), torch.ones(B.shape[1]), atol=1e-4)
    n = W2.shape[0]
    rel = (T.T @ W1).norm() / (B.T @ W1).norm()
    assert abs(rel.item() * n - 1) < 1e-3, rel.item() * n
    print(f"P2 released alignment = (1/n) x barycentric alignment "
          f"(n={n}: ratio*n = {rel.item()*n:.6f}; col-marginal dev "
          f"{d['col_marginal_maxdev']:.1e}, {d['niter']} iterations)")


def test_projection_fallback():
    T = torch.rand(6, 6)
    T[:, 2] = 0.0
    B, nb = r8.barycentric_projection(T)
    assert nb == 1 and B[2, 2] == 1.0 and B[:, 2].sum() == 1.0
    assert torch.allclose(B.sum(0), torch.ones(6))
    print("P3 barycentric projection: column-stochastic, zero column -> e_j")


def test_gates_and_identity(model):
    pool = torch.randint(0, model.config.vocab_size - 2, (2, 2, 48))
    blocks = od.get_blocks(model)
    n0 = len(blocks)
    b = r8.R8Builder(model, bary_kwargs=TINY_BARY, otdus_device="cpu")
    for i in range(n0 - 1):
        for arm in r8.ARMS:
            cand = b.build(i, arm)
            ok, mx = od.check_exact_recovery(model, pool, i, cand, DEV)
            assert ok, f"V1 {arm} i={i}: max {mx}"
        cz = b.build(i, "otdus_zero")
        assert float(cz.self_attn.o_proj.weight.abs().max()) == 0.0
        ok, mx = r8.check_identity_insertion(model, pool[0], i, cz, DEV, 1.0)
        assert ok, f"V2 i={i}: max {mx}"
        cr = b.build(i, "otdus_released")       # released != zero (sanity)
        ok2, mx2 = r8.check_identity_insertion(model, pool[0], i, cr, DEV, 1.0)
        assert not ok2 and mx2 > 0
        assert len(od.get_blocks(model)) == n0                       # V3
        assert model.config.num_hidden_layers == n0                  # V3
    assert set(b.diag) == {str(i) for i in range(n0 - 1)}
    d0 = b.diag["0"]
    assert {"plans", "released", "aligned"} <= set(d0)
    print(f"V1 gamma=0 bit-exact: {len(r8.ARMS)} arms x {n0-1} positions; "
          "V2 otdus_zero identity at gamma=1; V3 restored")


def test_gauge(model):
    blk = od.get_blocks(model)[2]
    rel, dev = r8.gauge_fix_function_check(blk)
    assert rel < 1e-5 and dev < 1e-5, (rel, dev)
    root = otbli_available()
    if root:
        sys.path.insert(0, root)
        from otbli.atomize import mlp_atoms
        X = r8.gauge_fixed_descriptors(blk)
        Y = mlp_atoms(blk, gauge_fix=True).float()
        assert torch.equal(X, Y), (X - Y).abs().max()
        msg = "descriptors == otbli.atomize.mlp_atoms(gauge_fix=True)"
    else:
        msg = "otbli not found: descriptor equality NOT checked"
    print(f"V4 gauge fix: rel change {rel:.1e}, ||up_r||-1 {dev:.1e}; {msg}")


def test_determinism(model):
    b = r8.R8Builder(model, bary_kwargs=TINY_BARY, otdus_device="cpu")
    for arm in r8.ARMS:
        h1 = r8.state_hash(b.build(1, arm))
        b.reset()
        h2 = r8.state_hash(b.build(1, arm))
        assert h1 == h2, arm
    # gauge-fixed barycenter differs from otdepth's plain-descriptor barycenter
    c_gf = r8.build_barycenter_gf(model, 1, 0.5, TINY_BARY)
    c_pl = od.build_candidate(model, 1, "barycenter", 0.5, 0, TINY_BARY)
    assert r8.state_hash(c_gf) != r8.state_hash(c_pl)
    print("D  rebuilt candidates identical for every arm")


def run(cmd, log):
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(open(log).read()[-4000:])
        raise SystemExit(f"FAILED: {' '.join(cmd)}")
    return open(log).read()


def make_tiny_checkpoint(d, vocab=4000, n_layers=12):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab_map = {"[UNK]": 0}
    for k in range(vocab - 2):
        vocab_map[f"w{k}"] = k + 1
    vocab_map["<eos>"] = vocab - 1
    tk = Tokenizer(models.WordLevel(vocab=vocab_map, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]",
                                  eos_token="<eos>")
    tok.save_pretrained(d)
    m = tiny_llama(n_layers=n_layers, vocab=vocab)
    m.config.eos_token_id = vocab - 1
    m.save_pretrained(d)


def write_pool(path, n_docs, seed, vocab=4000):
    rng = np.random.default_rng(seed)
    with open(path, "w") as f:
        for _ in range(n_docs):
            n = int(rng.integers(30, 90))
            words = rng.zipf(1.3, size=n) % (vocab - 2)
            f.write(json.dumps({"text": " ".join(f"w{w}" for w in words)})
                    + "\n")


def test_pools(tmp):
    import pyarrow as pa
    import pyarrow.parquet as pq
    src = os.path.join(tmp, "parquet")
    os.makedirs(src)
    k = 0
    for fi in range(2):
        texts = []
        for r in range(30):
            texts.append("short" if r % 7 == 0 else f"doc {k} " + "x" * 250)
            k += 1
        tbl = pa.table({"text": texts, "id": [f"id{fi}_{r}" for r in range(30)],
                        "url": ["u"] * 30, "dump": ["CC-TEST"] * 30})
        pq.write_table(tbl, os.path.join(src, f"part-{fi:03d}.parquet"),
                       row_group_size=8)
    out = os.path.join(tmp, "pools_test")
    run([sys.executable, "make_pools_r8.py", "--local-parquet", src,
         "--dump", "CC-TEST", "--pool", "A=20", "--pool", "B=25",
         "--out", out], os.path.join(tmp, "pools.log"))
    A = [json.loads(x) for x in open(os.path.join(out, "A.jsonl"))]
    B = [json.loads(x) for x in open(os.path.join(out, "B.jsonl"))]
    man = json.load(open(os.path.join(out, "manifest.json")))
    assert len(A) == 20 and len(B) == 25
    assert not ({x["id"] for x in A} & {x["id"] for x in B})
    assert all(len(x["text"]) >= 200 for x in A + B)
    order = [(x["source_file"], x["source_row"]) for x in A + B]
    assert order == sorted(order)                         # file, then row order
    assert man["pools"][1]["first"]["index"] > man["pools"][0]["last"]["index"]
    assert man["skipped_short"] > 0
    print(f"POOL carving: ordered, disjoint, {man['skipped_short']} short docs "
          "skipped, manifest written")


def test_e2e(tmp):
    ck = os.path.join(tmp, "tiny_llama")
    make_tiny_checkpoint(ck)
    for name, n, seed in (("sel", 300, 1), ("conf", 300, 2), ("pile", 300, 3)):
        write_pool(os.path.join(tmp, f"{name}.jsonl"), n, seed)
    plan = os.path.join(tmp, "PLAN.md")
    open(plan, "w").write("test plan\n")
    runs = os.path.join(tmp, "runs")
    common = ["--model-key", ck, "--device", "cpu", "--batch-seqs", "2",
              "--seq-len", "64", "--plan", plan]
    sel = common + ["--pool", os.path.join(tmp, "sel.jsonl"), "--pool-tag",
                    "t_sel", "--n-batches", "4", "--positions", "0,5,9,10",
                    "--bary-rounds", "3", "--bary-iters", "20"]
    run([sys.executable, "run_screen_r8.py", *sel, "--arms",
         "otdus_released,otdus_aligned", "--out", f"{runs}/sel_otdus"],
        os.path.join(tmp, "screen_otdus.log"))
    log = run([sys.executable, "run_screen_r8.py", *sel, "--arms",
               "barycenter,naive,copy_next", "--refine-top", "2", "--out",
               f"{runs}/sel_ours"], os.path.join(tmp, "screen_ours.log"))
    n_locked = 0
    for sd, arms in ((f"{runs}/sel_otdus", ("otdus_released", "otdus_aligned")),
                     (f"{runs}/sel_ours", ("barycenter", "naive", "copy_next"))):
        meta = json.load(open(os.path.join(sd, "run_meta.json")))
        assert meta["plan_sha256"] and meta["exact_recovery"]
        for arm in arms:
            S = json.load(open(os.path.join(sd, arm, "summary.json")))
            assert S["positions"] == [0, 5, 9, 10] and len(S["screen"]) == 4
            z = np.load(os.path.join(sd, arm, "screen.npz"))
            assert z["diffs"].shape == (4, len(od.FULL_GRID), 4)
            assert S["exact_recovery"]["bit_exact"]
            assert S["exact_recovery"]["deterministic_rebuild"]
            assert S["rebuild_mismatches"] == []
            assert os.path.exists(os.path.join(sd, arm, "screen_records.json"))
            if S["loss_only"] is not None:
                lk = S["locked"]["lossonly"]
                assert os.path.exists(lk["path"])
                assert od.sha256_file(lk["path"]) == lk["file_sha256"]
                n_locked += 1
    assert os.path.exists(f"{runs}/sel_otdus/otdus_diagnostics.json")
    run([sys.executable, "r8_oos.py", *common, "--pool",
         os.path.join(tmp, "conf.jsonl"), "--pool-tag", "t_conf",
         "--n-batches", "5", "--screen-dirs",
         f"{runs}/sel_otdus,{runs}/sel_ours", "--boot", "500",
         "--out", f"{runs}/conf"], os.path.join(tmp, "oos.log"))
    O = json.load(open(f"{runs}/conf/oos.json"))
    assert set(O["arms"]) == set(r8.ARMS) and len(O["pairs"]) == 10
    assert sum(p["primary"] for p in O["pairs"]) == 3
    run([sys.executable, "run_screen_r8.py", *common, "--pool",
         os.path.join(tmp, "pile.jsonl"), "--pool-tag", "t_pile",
         "--n-batches", "4", "--positions", "0,9", "--bary-rounds", "3",
         "--bary-iters", "20", "--arms", ",".join(r8.ARMS), "--refine-top",
         "0", "--no-lock", "--out", f"{runs}/pile"],
        os.path.join(tmp, "pile.log"))
    run([sys.executable, "r8_preflight.py", *common, "--pool",
         os.path.join(tmp, "sel.jsonl"), "--no-expect", "--v1-position", "3",
         "--v4-positions", "0,3", "--out", f"{tmp}/preflight.json"],
        os.path.join(tmp, "preflight.log"))
    P = json.load(open(f"{tmp}/preflight.json"))
    assert P["passed"], P["failed"]
    out = os.path.join(tmp, "results")
    run([sys.executable, os.path.join("review", "r8", "analyze_r8.py"),
         "--screen-dirs", f"{runs}/sel_otdus,{runs}/sel_ours", "--oos-dir",
         f"{runs}/conf", "--pile-dir", f"{runs}/pile", "--preflight",
         f"{tmp}/preflight.json", "--out", out],
        os.path.join(tmp, "analyze.log"))
    for f in ("r8_report.md", "r8_cells.csv", "r8_results.json"):
        assert os.path.exists(os.path.join(out, f)), f
    print(f"E2E screen (2 jobs) -> OOS -> Pile screen -> preflight -> analysis "
          f"OK ({n_locked} arms locked a loss-only cell)")
    return out


def test_J_path(tmp):
    """The J-retained branch (refinement at the J-best position, J lock,
    locked confirmation) is never reached on a tiny random model. Force it by
    replacing od.select_gamma IN THIS TEST ONLY with a rule that retains the
    smallest-dL constrained gamma, then run the screen and OOS in-process."""
    import run_screen_r8
    import r8_oos
    ck = os.path.join(tmp, "tiny_llama")
    if not os.path.exists(ck):
        make_tiny_checkpoint(ck)
        for name, n, seed in (("sel", 300, 1), ("conf", 300, 2)):
            write_pool(os.path.join(tmp, f"{name}.jsonl"), n, seed)
    real, real_eff = od.select_gamma, od.EPS_EFF

    def fake_select(records):
        lo = run_screen_r8.lo_constrained_best(records)
        return (lo[0], lo[1]) if lo and lo[1] < 0 else (0.0, 0.0)

    od.select_gamma = fake_select
    # C_eff includes a CPU wall-clock latency ratio, which is noisy on a busy
    # machine; lift its tolerance here so the forced path does not depend on it
    od.EPS_EFF = 1e9
    argv = sys.argv
    try:
        common = ["--model-key", ck, "--device", "cpu", "--batch-seqs", "2",
                  "--seq-len", "64", "--plan", os.path.join(tmp, "nope.md")]
        sys.argv = ["run_screen_r8.py", *common, "--pool",
                    os.path.join(tmp, "sel.jsonl"), "--pool-tag", "t_sel",
                    "--n-batches", "4", "--positions", "0,5", "--arms",
                    "copy_next", "--refine-top", "1",
                    "--out", os.path.join(tmp, "runsJ", "sel")]
        run_screen_r8.main()
        S = json.load(open(os.path.join(tmp, "runsJ", "sel", "copy_next",
                                        "summary.json")))
        assert S["n_retained_screen"] >= 1 and S["J_selection"] is not None
        assert os.path.exists(S["locked"]["J"]["path"])
        sys.argv = ["r8_oos.py", *common, "--pool",
                    os.path.join(tmp, "conf.jsonl"), "--pool-tag", "t_conf",
                    "--n-batches", "5", "--arms", "copy_next", "--screen-dirs",
                    os.path.join(tmp, "runsJ", "sel"), "--boot", "300",
                    "--out", os.path.join(tmp, "runsJ", "conf")]
        r8_oos.main()
        O = json.load(open(os.path.join(tmp, "runsJ", "conf", "oos.json")))
        e = O["arms"]["copy_next"]["J"]
        assert isinstance(e["confirmed"], bool) and len(e["ci"]) == 2
    finally:
        od.select_gamma, od.EPS_EFF = real, real_eff
        sys.argv = argv
    print(f"J  forced retained gate: refine + J lock + locked confirmation "
          f"(confirmed={e['confirmed']}) exercised")


def main():
    model = tiny_llama()
    test_port_fidelity(model)
    test_one_over_n(model)
    test_projection_fallback()
    test_gates_and_identity(model)
    test_gauge(model)
    test_determinism(model)
    if otbli_available() is None or not os.path.exists(
            os.path.expanduser("~/otbli/otbli/config.py")):
        raise SystemExit("~/otbli/otbli/config.py not found: otdepth."
                         "select_gamma imports GateConfig from ~/otbli. Link it "
                         "first (see RUNBOOK) and re-run.")
    with tempfile.TemporaryDirectory() as tmp:
        test_pools(tmp)
        out = test_e2e(tmp)
        test_J_path(tmp)
        if os.environ.get("R8_KEEP_TEST_REPORT"):
            import shutil
            shutil.copytree(out, os.environ["R8_KEEP_TEST_REPORT"],
                            dirs_exist_ok=True)
    print("ALL R8 TESTS PASSED")


if __name__ == "__main__":
    main()
