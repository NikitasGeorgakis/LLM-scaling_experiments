#!/usr/bin/env python3
"""Tests of the code of R10-R14 on small random models (CPU, no downloads, about
fifteen minutes):   OMP_NUM_THREADS=1 python3 test_r10.py

Written on 28 December 2026, after the runs. The plans of R10, R12 and R13 cite
tests that ran before them (review/r10/tests, review/r12/tests) and are not in
this repository. These are new tests of the same statements.

  N1  run_screen_r10.py gives the records, the per-batch differences and the
      selection of run_screen.py: GPT-2 and GPT-NeoX, the four constructions,
      every position, full grid
  N2  the same against run_screen_r8.py for a Llama model, with the state hash
      of every block; also with refinement and locking switched on
  N3  a list of gates (--gammas) gives the records of the full grid at them
  N4  hard_ot on Llama is the exact variant of r9_perm.py
  N5  gamma = 0 is bit-exact and a second build has the same state hash, for
      every architecture, construction and position; a screen leaves the
      model as it was
  N6  the runner stops if the base loss is not the expected one
  N7  the rule of the second stage, as written in r11.sbatch, r12.sbatch and
      r13.sbatch, picks the positions with the lowest minima
  N8  oos_r14.py gives the records of run_screen.py and run_screen_r8.py on
      the confirmation pool, and flags a block with another state hash
  N9  run_screen.py and run_screen_r10.py as separate processes, with the
      batches of the screens (8 x 1024 tokens) and nothing replaced
  N10 N1 and N2 again where the rule keeps a gate: the gates, their intervals,
      the refinement and the locked blocks. J keeps no gate in N1 and N2, so
      its four penalty weights are set to 0 here, in both runners

Equal means equal: no tolerance is used in a comparison of two runs. C_eff
contains a measured latency, so two runs of the same code differ in it. In N1-N8
the clock is replaced by a counter, in both runners, and C_eff is compared too;
in N9 it is left out, with the fields that depend on it. The models have 5
blocks of width 32. Their random weight matrices are 8 times larger than at the
usual initialisation, so that an inserted block changes the loss in both
directions and some cells fall outside the tolerances of the rule.

Needs ~/otbli/otbli/config.py, like the runs (RUNBOOK.md). Outputs, with the
present otdepth.py and with that of tag v2.2, which the jobs used: review/r10/outputs/.
"""
import contextlib
import dataclasses
import hashlib
import itertools
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import otdepth as od                      # noqa: E402
import r8_constructions as r8             # noqa: E402
import r10_constructions as r10           # noqa: E402
import test_r9 as t9                      # noqa: E402  (small models, pools)

GELU = (("gpt2", "GPT-2"), ("neox", "GPT-NeoX"))
ALL = GELU + (("llama", "Llama"),)
R8_ARMS = ("barycenter", "naive", "copy_next")          # R8 has no hard_ot
OTDUS = ("otdus_released", "otdus_aligned")
JOB = ("--refine-top", "0", "--no-lock")                # as every job of R10-R13
N_BATCHES = 4
CLOCK = ("Ceff", "feasible", "gamma_star", "dL_sel", "ci_lo", "ci_hi")
FILES = ("run_screen_r10.py", "r10_constructions.py", "run_screen.py",
         "run_screen_r8.py", "r8_constructions.py", "r9_perm.py",
         "oos_r14.py", "otdepth.py")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def counting_clock():
    """time.perf_counter, which only the latency term of C_eff reads, advances
    by one at every reading: the latency of the block is then 0."""
    n = itertools.count()
    with mock.patch("time.perf_counter", lambda: float(next(n))):
        yield


def run(tmp, module, name, *argv):
    """main() of a script in this process, with small batches; output folder"""
    out = os.path.join(tmp, name)
    with counting_clock():
        t9.run_inprocess(module, [*argv, "--n-batches", str(N_BATCHES),
                                  "--device", "cpu", "--out", out],
                         out + ".log")
    return out


def load(folder):
    S = json.load(open(os.path.join(folder, "summary.json")))
    z = np.load(os.path.join(folder, "screen.npz"))
    return S, {k: z[k] for k in z.files if k != "meta"}


def differences(a, b, at=""):
    """where two JSON values differ; [] if they are equal"""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{at}: keys {sorted(set(a) ^ set(b))}"]
        return [d for k in a for d in differences(a[k], b[k], f"{at}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{at}: lengths {len(a)}, {len(b)}"]
        return [d for k, (x, y) in enumerate(zip(a, b))
                for d in differences(x, y, f"{at}/{k}")]
    return [] if type(a) is type(b) and a == b else [f"{at}: {a!r}, {b!r}"]


def assert_same(a, b, what):
    d = differences(a, b)
    assert not d, f"{what}: {len(d)} differences, first {d[:3]}"


def assert_same_arrays(a, b, what):
    assert set(a) == set(b), (what, sorted(set(a) ^ set(b)))
    for k in a:
        assert a[k].shape == b[k].shape and np.array_equal(a[k], b[k]), (what, k)


def common(rows, keys, drop=()):
    return [{k: r[k] for k in keys if k not in drop} for r in rows]


def state(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode() + v.cpu().numpy().tobytes())
    return h.hexdigest()


def checkpoint(folder, arch):
    t9.tokenizer_dir(folder)
    m = t9.tiny(arch)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.mul_(8)
    m.save_pretrained(folder)
    return folder


def kinds(records):
    """how many cells lower the loss, and how many exceed a tolerance"""
    R = [r for rec in records.values() for r in rec.values() if r["gamma"] > 0]
    return (sum(r["dL_raw"] < 0 for r in R),
            sum(r["KL"] > od.EPS_KL or r["rep"] > od.EPS_REP for r in R))


def setup(tmp):
    """one checkpoint per architecture and two disjoint pools"""
    ck = {a: checkpoint(os.path.join(tmp, a), a) for a, _ in ALL}
    pool = {}
    for tag, seed in (("sel", 11), ("conf", 12)):
        pool[tag] = os.path.join(tmp, tag + ".jsonl")
        t9.write_pool(pool[tag], 400, seed)
    return ck, pool


# ---------------------------------------------------------------------------
# the runner against the earlier runners
# ---------------------------------------------------------------------------

def gelu_screens(tmp, ck, pool, arch, arms, tag):
    """a full screen of each construction with both runners, which must agree;
    yields the construction, its summary and its arrays"""
    out = run(tmp, "run_screen_r10", f"{arch}_{tag}_r10", "--model-key", ck[arch],
              "--arms", ",".join(arms), "--pool", pool["sel"], "--pool-tag", "A",
              "--grid", "full", "--positions", "all", *JOB)
    for arm in arms:
        ref = run(tmp, "run_screen", f"{arch}_{tag}_{arm}_ref", "--model-key",
                  ck[arch], "--construction", arm, "--pool", pool["sel"],
                  "--grid", "full", "--positions", "all")
        (S0, z0), (S1, z1) = load(ref), load(os.path.join(out, arm))
        what = f"{arch} {arm}"
        for k in set(S0) - {"screen", "wallclock_s"}:
            assert_same(S0[k], S1[k], f"{what} {k}")
        assert_same(S0["screen"], common(S1["screen"], S0["screen"][0]),
                    f"{what} rows")
        assert_same_arrays(z0, z1, what)
        yield arm, S1, z1


def test_gelu(tmp, ck, pool):
    full = {}
    for arch, name in GELU:
        n_rec = n_dif = 0
        seen, kind = [], np.zeros(2, dtype=int)
        for arm, S1, z1 in gelu_screens(tmp, ck, pool, arch, r10.ARMS, "full"):
            what = f"{name} {arm}"
            assert all(r[f"{g}"]["dL_raw"] == d for r, row in
                       zip(S1["records"].values(), z1["diffs"].mean(2))
                       for g, d in zip(S1["grid"][1:], row[1:])), what
            n_rec += sum(len(r) - 1 for r in S1["records"].values())
            n_dif += z1["diffs"][:, 1:].size
            assert np.all(z1["diffs"][:, -1] != 0), what       # gamma = 1 acts
            seen.append(z1["diffs"])
            kind += kinds(S1["records"])
            full[arch, arm] = S1, z1
        # the comparison can fail: no two constructions have the same records
        assert not any(np.array_equal(x, y)
                       for x, y in itertools.combinations(seen, 2))
        print(f"N1 {name}: run_screen_r10.py == run_screen.py for "
              f"{', '.join(r10.ARMS)}: {n_rec} records and {n_dif} per-batch "
              f"differences equal ({kind[0]} records with a lower loss, {kind[1]} "
              "outside a tolerance)")
    return full


def llama_screens(tmp, ck, pool, arms, tag, *opts):
    """the output folders of the two runners"""
    argv = ("--model-key", ck["llama"], "--arms", ",".join(arms), "--pool",
            pool["sel"], "--pool-tag", "sel", "--grid", "full", "--positions",
            "all", "--plan", "review/r8/PLAN.md", *opts)
    return (run(tmp, "run_screen_r8", f"llama_{tag}_r8", *argv),
            run(tmp, "run_screen_r10", f"llama_{tag}_r10", *argv))


def same_llama_screen(d8, d10, arm):
    """asserts that the two folders agree, times and paths aside"""
    def plain(S):
        S = {k: v for k, v in S.items() if k not in ("t_build_s", "t_eval_s")}
        S["locked"] = {k: {f: x for f, x in v.items()
                           if f not in ("path", "file_sha256")}
                       for k, v in S["locked"].items()}
        return S
    (S0, z0), (S1, z1) = (load(os.path.join(d, arm)) for d in (d8, d10))
    assert_same(plain(S0), plain(S1), f"Llama {arm}")
    assert_same_arrays(z0, z1, f"Llama {arm}")
    if S1["refine_at"]:
        r0, r1 = (np.load(os.path.join(d, arm, "refine.npz")) for d in (d8, d10))
        assert_same_arrays(dict(r0), dict(r1), f"Llama {arm} refinement")
    return S1, z1


def test_llama(tmp, ck, pool):
    job = llama_screens(tmp, ck, pool, R8_ARMS, "job", *JOB)
    whole = llama_screens(tmp, ck, pool, R8_ARMS, "whole", "--refine-top", "2")
    n, kind = 0, np.zeros(2, dtype=int)
    for arm in R8_ARMS:
        Sa, za = same_llama_screen(*job, arm)
        Sb, zb = same_llama_screen(*whole, arm)
        assert Sb["refine_at"] and Sb["locked"]["lossonly"]["state_sha256"] \
            == Sb["cand_sha256"][str(Sb["loss_only"]["i"])]
        # refinement and locking come after the screen and do not change it
        assert_same(Sa["records"], Sb["records"], f"Llama {arm} without refinement")
        assert_same_arrays(za, zb, f"Llama {arm} without refinement")
        n += sum(len(r) - 1 for r in Sa["records"].values())
        kind += kinds(Sa["records"])
    print(f"N2 Llama: run_screen_r10.py == run_screen_r8.py for "
          f"{', '.join(R8_ARMS)}: {n} records and all state hashes equal "
          f"({kind[0]} records with a lower loss, {kind[1]} outside a tolerance); "
          "the same again with refinement and locking")


def test_gamma_list(tmp, ck, pool, full):
    n = 0
    for arch, name in ALL:
        argv = ("--model-key", ck[arch], "--arms", ",".join(r10.ARMS), "--pool",
                pool["sel"], "--pool-tag", "A", "--positions", "all", *JOB)
        if arch == "llama":
            out = run(tmp, "run_screen_r10", "llama_full", *argv, "--grid", "full")
            full.update({(arch, a): load(os.path.join(out, a)) for a in r10.ARMS})
        for k, gates in enumerate(("0.01,0.03,0.1", "0.2,0.5,1")):
            out = run(tmp, "run_screen_r10", f"{arch}_list{k}", *argv,
                      "--gammas", gates)
            for arm in r10.ARMS:
                S1, z1 = load(os.path.join(out, arm))
                S0, z0 = full[arch, arm]
                assert S1["grid"] == [0.0] + [float(x) for x in gates.split(",")]
                at = [S0["grid"].index(g) for g in S1["grid"]]
                for i, rec in S1["records"].items():
                    assert_same({g: S0["records"][i][g] for g in rec}, rec,
                                f"{name} {arm} position {i}")
                    n += len(rec) - 1
                assert np.array_equal(z0["diffs"][:, at], z1["diffs"])
                assert_same(S0["cand_sha256"], S1["cand_sha256"], arm)
    print(f"N3 --gammas: {n} records equal those of the full grid (GPT-2, "
          "GPT-NeoX, Llama)")


def test_exact_llama(tmp, ck, pool, full):
    S, z = full["llama", "hard_ot"]
    out = run(tmp, "r9_perm", "llama_perm", "--model-key", ck["llama"],
              "--positions", ",".join(map(str, S["positions"])), "--pool",
              pool["sel"], "--gammas", "0.1,0.2,0.5,1.0", "--lap-threads", "2",
              "--boot", "200")
    P = json.load(open(os.path.join(out, "summary.json")))
    d = np.load(os.path.join(out, "diffs.npz"))
    assert P["L0"] == S["L0_sel"]
    n = 0
    for k, i in enumerate(S["positions"]):
        q = P["positions"][str(i)]
        for kg, g in enumerate(P["gammas"]):
            r = q["records"]["hard"][f"{g}"]
            assert_same({f: S["records"][str(i)][f"{g}"][f]
                         for f in ("loss", "dL_raw", "KL", "rep")},
                        {f: r[f] for f in ("loss", "dL_raw", "KL", "rep")},
                        f"hard_ot position {i}, gamma {g}")
            assert np.array_equal(z["diffs"][k, S["grid"].index(g)],
                                  d[f"diffs_p{i}_hard"][kg])
            n += 1
        assert abs(q["exact_objective"]["hard"]["rel_gap_to_D2_over_4"]) < 1e-6
    print(f"N4 Llama hard_ot == the exact variant of r9_perm.py: {n} records "
          "and their per-batch differences equal")


def test_builds(ck):
    n = 0
    for arch, name in ALL:
        model, _ = od.load_model(ck[arch], None, "float32", "cpu")
        before = state(model)
        g = torch.Generator().manual_seed(3)
        batch = torch.randint(0, t9.VOCAB - 2, (2, 2, 64), generator=g)
        base, probes = od.base_pass(model, batch, "cpu")
        bary = dict(eta=0.05, rounds=25, sinkhorn_iters=80, cost_norm="mean")
        for i in range(len(od.get_blocks(model)) - 1):
            for arm in r10.ARMS:
                one, two = (r10.R10Builder(model, 0.5, bary, "cpu").build(i, arm)
                            for _ in range(2))
                assert r8.state_hash(one) == r8.state_hash(two), (name, arm, i)
                ok, mx = od.check_exact_recovery(model, batch, i, one, "cpu")
                assert ok and mx == 0.0, (name, arm, i, mx)
                od.eval_candidate(model, batch, base, probes, i, one, [0.0, 1.0],
                                  "cpu")
                n += 1
        assert state(model) == before, name
        again, _ = od.base_pass(model, batch, "cpu")
        assert np.array_equal(base, again), name
    print(f"N5 gamma = 0 bit-exact and second build identical: {n} blocks; "
          "models unchanged")


def test_expect_L0(tmp, ck, pool, full):
    L0 = full["gpt2", "naive"][0]["L0_sel"]
    argv = ("--model-key", ck["gpt2"], "--arms", "naive", "--pool", pool["sel"],
            "--pool-tag", "A", "--positions", "1", *JOB, "--expect-L0")
    run(tmp, "run_screen_r10", "L0_right", *argv, repr(L0))
    M = json.load(open(os.path.join(tmp, "L0_right", "run_meta.json")))
    assert M["L0_check"]["diff"] == 0.0
    try:
        run(tmp, "run_screen_r10", "L0_wrong", *argv, repr(L0 + 2e-5))
    except SystemExit as e:
        assert "L0 differs" in str(e), e
    else:
        raise AssertionError("a wrong base loss was accepted")
    assert not os.path.exists(os.path.join(tmp, "L0_wrong", "naive"))
    print("N6 --expect-L0: the right base loss passes, one that is 2e-5 off "
          "stops the runner")


# ---------------------------------------------------------------------------
# the second stage; the evaluation of R14
# ---------------------------------------------------------------------------

def test_second_stage(tmp):
    """the lines of the job scripts, against the rule computed here"""
    n = 0
    for script in ("r11.sbatch", "r12.sbatch", "r13.sbatch"):
        text = open(os.path.join(HERE, script)).read()
        code = re.findall(r'POS2=\$\(python3 - [^\n]*<<\'PY\'\n(.*?)\nPY\n\)',
                          text, re.S)
        assert len(code) == 1, script

        def positions(summary, k, extra):
            p = subprocess.run([sys.executable, "-", summary, str(k), extra],
                               input=code[0], text=True, capture_output=True)
            assert p.returncode == 0, p.stderr
            return p.stdout.strip()

        for arch, _ in GELU:
            for arm in r10.ARMS:
                d = os.path.join(tmp, f"{arch}_list0", arm)
                S, z = load(d)
                low = z["diffs"][:, 1:].mean(2).min(1)
                top = (sorted(np.array(S["positions"])[np.argsort(low)][:3].tolist())
                       if low.min() < 0 else [])
                f = os.path.join(d, "summary.json")
                assert positions(f, 3, "-") == ",".join(map(str, top)), (script, d)
                assert positions(f, 3, "0,3") == ",".join(
                    map(str, sorted({*top, 0, 3}))), (script, d)
                n += 1
        f = os.path.join(tmp, "worse.json")            # every minimum is >= 0
        json.dump({"records": {str(i): {"0.0": {"dL_raw": 0.0}, "0.1": {"dL_raw": x}}
                               for i, x in enumerate((0.0, 1e-3, 2e-3))}},
                  open(f, "w"))
        assert positions(f, 3, "-") == "" and positions(f, 3, "2") == "2", script
    print(f"N7 second stage of r11, r12 and r13.sbatch: the three lowest minima "
          f"and the fixed positions in {n} screens; none if no minimum is < 0")


def test_oos(tmp, ck, pool, full):
    n = 0
    for arch, name in ALL:
        # full screens: "sel" to choose the cells, "conf" to compare with
        sel = {a: full[arch, a][0] for a in r10.ARMS}
        conf = {}
        if arch == "llama":
            for tag, arms, S in (("sel", OTDUS, sel), ("conf", OTDUS + R8_ARMS, conf)):
                out = run(tmp, "run_screen_r8", f"llama_oos_{tag}", "--model-key",
                          ck[arch], "--arms", ",".join(arms), "--pool", pool[tag],
                          "--pool-tag", tag, *JOB, "--plan", "review/r8/PLAN.md")
                S.update({a: load(os.path.join(out, a)) for a in arms})
            sel.update({a: sel[a][0] for a in OTDUS})
            # not in R8; the block is tested in N4
            out = run(tmp, "run_screen_r10", "llama_oos_hard", "--model-key", ck[arch],
                      "--arms", "hard_ot", "--pool", pool["conf"], "--pool-tag",
                      "conf", *JOB)
            conf["hard_ot"] = load(os.path.join(out, "hard_ot"))
        else:
            for a in r10.ARMS:
                conf[a] = load(run(tmp, "run_screen", f"{arch}_{a}_conf", "--model-key",
                                   ck[arch], "--construction", a, "--pool",
                                   pool["conf"], "--grid", "full"))
        sha = od.sha256_file(pool["sel"])
        cells = []
        for arm, S in sel.items():          # the best cell on the selection pool
            dl, g, i = min((r["dL_raw"], r["gamma"], int(i))
                           for i, rec in S["records"].items() for r in rec.values()
                           if r["gamma"] > 0 and r["KL"] <= od.EPS_KL
                           and r["rep"] <= od.EPS_REP)
            cells.append(dict(screen="t", arm=arm, i=i, gamma=g, dL_sel=dl,
                              rel_sel=dl / S["L0_sel"],
                              cand_sha256=S["cand_sha256"][str(i)],
                              selection_pool="sel", selection_pool_sha256=sha))
        cells[1]["cand_sha256"] = "0" * 64                  # not this block
        job = dict(model_key=ck[arch], revision=None, pool=pool["conf"],
                   pool_tag="conf", cells=cells,
                   L0_conf_expected=conf["naive"][0]["L0_sel"])
        cfile = os.path.join(tmp, f"{arch}_cells.json")
        json.dump({"jobs": {"ok": job, "same_pool": dict(
            job, pool=pool["sel"], pool_tag="sel", L0_conf_expected=None)}},
            open(cfile, "w"))
        argv = ("--model-key", ck[arch], "--cells", cfile, "--boot", "200")
        out = run(tmp, "oos_r14", f"{arch}_oos", *argv, "--pool", pool["conf"],
                  "--pool-tag", "conf", "--job", "ok")
        O = json.load(open(os.path.join(out, "oos.json")))
        z = np.load(os.path.join(out, "oos_per_batch.npz"))
        assert [c["hash_match"] for c in O["cells"]] == \
            [k != 1 for k in range(len(cells))]
        for c in O["cells"]:
            S, zc = conf[c["arm"]]
            r = S["records"][str(c["i"])][f"{c['gamma']}"]
            what = f"{name} {c['arm']}"
            assert_same([c["dL_conf"], c["KL"], c["rep"]],
                        [r["dL_raw"], r["KL"], r["rep"]], what)
            assert np.array_equal(z[f"t__{c['arm']}"],
                                  zc["diffs"][c["i"], S["grid"].index(c["gamma"])]), what
            assert O["base_losses"] == S["base_sel_losses"], what
            n += 1
        assert len(O["pairs"]) == len(cells) * (len(cells) - 1) // 2
        for p in O["pairs"]:
            d = z[f"t__{p['first']}"] - z[f"t__{p['second']}"]
            assert p["mean"] == float(d.mean())
        try:
            run(tmp, "oos_r14", f"{arch}_same_pool", *argv, "--pool", pool["sel"],
                "--pool-tag", "sel", "--job", "same_pool")
        except SystemExit as e:
            assert "is its selection pool" in str(e), e
        else:
            raise AssertionError("evaluated on the selection pool")
    print(f"N8 oos_r14.py: {n} cells equal the full screens of the confirmation "
          "pool; other state hash flagged, selection pool refused")


# ---------------------------------------------------------------------------
# the scripts as they are
# ---------------------------------------------------------------------------

def test_processes(tmp, ck):
    pool = os.path.join(tmp, "large.jsonl")
    t9.write_pool(pool, 400, 13)                 # 2 batches of 8 x 1024 tokens
    n = 0
    for arch, arm in (("gpt2", "barycenter"), ("neox", "hard_ot")):
        ref, new = (os.path.join(tmp, f"{arch}_{x}") for x in ("process", "process_r10"))
        argv = ["--model-key", ck[arch], "--pool", pool, "--n-batches", "2",
                "--grid", "full", "--positions", "1", "--device", "cpu"]
        t9.run([sys.executable, "run_screen.py", *argv, "--construction", arm,
                "--out", ref], ref + ".log")
        S0, z0 = load(ref)
        t9.run([sys.executable, "run_screen_r10.py", *argv, "--arms", arm,
                "--pool-tag", "A", *JOB, "--expect-L0", repr(S0["L0_sel"]),
                "--out", new], new + ".log")
        S1, z1 = load(os.path.join(new, arm))
        assert_same(S0["base_sel_losses"], S1["base_sel_losses"], arm)
        a, b = (common(S["records"]["1"].values(), S["records"]["1"]["0.1"], CLOCK)
                for S in (S0, S1))
        assert_same(a, b, f"{arch} {arm}, separate processes")
        assert np.array_equal(z0["diffs"], z1["diffs"])
        n += len(a) - 1
    print(f"N9 separate processes, batches of 8 x 1024 tokens: {n} records equal")


def test_kept_gate(tmp, ck, pool):
    cfg = dataclasses.replace(od._paper_gate_config(), lam_KL=0.0, lam_rep=0.0,
                              lam_eff=0.0, lam_gamma=0.0)
    kept = {}
    with mock.patch.object(od, "_paper_gate_config", lambda: cfg):
        for arch, name in GELU:
            rows = [r for _, S, _ in gelu_screens(tmp, ck, pool, arch,
                                                  ("hard_ot", "naive"), "kept")
                    for r in S["screen"] if r["gamma_star"] > 0]
            assert rows and all(r["ci_lo"] < r["dL_sel"] < r["ci_hi"] for r in rows)
            kept[name] = len(rows)
        d = llama_screens(tmp, ck, pool, ("barycenter", "naive"), "kept",
                          "--refine-top", "1")
        kept["Llama"] = locked = 0
        for arm in ("barycenter", "naive"):
            S, _ = same_llama_screen(*d, arm)
            kept["Llama"] += S["n_retained_screen"]
            locked += "J" in S["locked"]
        assert kept["Llama"] and locked
    print("N10 J without its penalty terms keeps a gate at "
          + ", ".join(f"{n} positions ({k})" for k, n in kept.items())
          + f": gates, intervals, refinement and {locked} locked blocks equal")


def main():
    if not os.path.exists(os.path.expanduser("~/otbli/otbli/config.py")):
        raise SystemExit("~/otbli/otbli/config.py not found (see RUNBOOK.md)")
    os.chdir(HERE)
    import scipy
    import transformers
    print(f"python {platform.python_version()}, torch {torch.__version__}, "
          f"transformers {transformers.__version__}, numpy {np.__version__}, "
          f"scipy {scipy.__version__}")
    for f in FILES:
        print(f"{od.sha256_file(os.path.join(HERE, f))}  {f}")
    with tempfile.TemporaryDirectory() as tmp:
        ck, pool = setup(tmp)
        full = test_gelu(tmp, ck, pool)
        test_llama(tmp, ck, pool)
        test_gamma_list(tmp, ck, pool, full)
        test_exact_llama(tmp, ck, pool, full)
        test_builds(ck)
        test_expect_L0(tmp, ck, pool, full)
        test_second_stage(tmp)
        test_oos(tmp, ck, pool, full)
        test_processes(tmp, ck)
        test_kept_gate(tmp, ck, pool)
    print("ALL R10 TESTS PASSED")


if __name__ == "__main__":
    main()
