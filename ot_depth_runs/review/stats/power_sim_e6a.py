#!/usr/bin/env python3
"""Power and false-positive rate of the accuracy-domain rule used in E6a,
for an effect size derived from Eyal et al. (2025).

Effect size. Eyal et al. report a mean RELATIVE score change of +8.8%,
(dup - base)/base, for duplicating one early layer once, averaged over four
Pythia models and ten BigBench tasks. We convert it to accuracy points with
our own zero-shot base accuracies (per task, from the E6a result files):
  S1  +8.8% of base accuracy on each of the ten BigBench tasks, none on the
      four control tasks (sciq, piqa, arc_easy, lambada) -- primary;
  S2  +8.8% of base accuracy on all fourteen tasks.

Rule simulated (otbli/otbli/task_protocol.py), per trial:
  selection half (stratified 50/50 split per task, as in split_questions):
    retained iff mean(d_sel) > delta = 0.01 AND the efficiency term of J is
    paid: mean(d_sel)/A0_sel > lam_eff*C_eff/eps_eff (KL, drift and gamma^2
    terms set to zero, i.e. the most favourable case for the candidate);
  confirmation half: accepted iff mean(d_conf) > delta AND the 95% CI of the
    paired difference has lower bound > 0 (code rule: percentile bootstrap,
    10,000 resamples; here its normal approximation, validated below).
  Reported alongside: the exact one-sided McNemar variant (p < 0.05 and
  mean > delta), which is how the paper text described the test.
Per-question model: base correctness ~ Bernoulli(A0_t); the candidate flips
a fraction D of answers (discordance), with net gain Delta_t:
  p(wrong->right) = (D + Delta_t) / (2 (1 - A0_t)),
  p(right->wrong) = (D - Delta_t) / (2 A0_t).
D is taken from the E6a data at gamma = 1 (full duplication, the setting of
Eyal et al.) and varied as a sensitivity analysis.
"""
import json, sys, numpy as np
from scipy import stats

RES = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "power_sim_e6a.json"
REL, DELTA, LAM_EFF, EPS_EFF = 0.088, 0.01, 0.05, 0.10
NTRIALS, SEED = 20000, 20261209


def load(model):
    d = json.load(open(f"{RES}/task_gate_{model}.json"))
    tasks = d["tasks"]
    pt = d["per_task_baseline"]
    n = np.array([pt[t]["n"] for t in tasks])
    a0 = np.array([pt[t]["acc"] for t in tasks])
    bb = np.array([t.startswith("bigbench") for t in tasks])
    n_sel = np.array([int(round(0.5 * k)) for k in n])        # split_questions
    n_conf = n - n_sel
    assert n_sel.sum() == d["n_sel"] and n_conf.sum() == d["n_conf"]
    # empirical discordance at gamma = 1 for the two Stage-B candidates
    D1 = [float((np.array(sb["paired"]["1.0"]) != 0).mean()) for sb in d["stage_b"]]
    Ceff = max(sb["eff"]["C_eff"] for sb in d["stage_b"])
    stage_a = [(a["dup_block"], a["dacc_gamma1"], a["ci"]) for a in d["stage_a"]]
    return dict(tasks=tasks, n=n, a0=a0, bb=bb, n_sel=n_sel, n_conf=n_conf,
                D1=D1, Ceff=Ceff, A0_sel=d["A0_sel"], stage_a=stage_a)


def flip_probs(a0, delta, D):
    D = np.maximum(D, np.abs(delta))           # discordance cannot be below |gain|
    p01 = (D + delta) / (2 * (1 - a0))
    p10 = (D - delta) / (2 * a0)
    return np.clip(p01, 0, 1), np.clip(p10, 0, 1)


def half(rng, n_t, a0, p01, p10, T):
    """Counts of gained (+1) and lost (-1) questions per trial, summed over tasks."""
    up = np.zeros(T, dtype=np.int64); dn = np.zeros(T, dtype=np.int64)
    for k, a, q01, q10 in zip(n_t, a0, p01, p10):
        probs = [(1 - a) * q01, a * q10]
        probs.append(1 - sum(probs))
        c = rng.multinomial(k, probs, size=T)
        up += c[:, 0]; dn += c[:, 1]
    return up, dn


def simulate(m, delta_t, D, rng, T=NTRIALS):
    p01, p10 = flip_probs(m["a0"], delta_t, D)
    us, ds = half(rng, m["n_sel"], m["a0"], p01, p10, T)
    uc, dc = half(rng, m["n_conf"], m["a0"], p01, p10, T)
    ns, nc = m["n_sel"].sum(), m["n_conf"].sum()
    mean_s = (us - ds) / ns
    thr_sel = max(DELTA, m["A0_sel"] * LAM_EFF * m["Ceff"] / EPS_EFF)
    # Keep the original thr_sel diagnostic for reproducibility, and
    # require the full score to give the same integer cutoff.
    protocol = max(DELTA, (abs(m["A0_sel"]) + 1e-8) * LAM_EFF * m["Ceff"] / EPS_EFF)
    if np.floor(thr_sel * ns) != np.floor(protocol * ns):
        raise ValueError("Archived threshold differs on attainable gains")
    sel = mean_s > protocol
    mean_c = (uc - dc) / nc
    var_c = ((uc + dc) / nc - mean_c ** 2) * nc / (nc - 1)
    lo = mean_c - 1.959964 * np.sqrt(var_c / nc)
    conf_ci = (mean_c > DELTA) & (lo > 0)
    p_mcn = stats.binom.sf(uc - 1, uc + dc, 0.5)          # one-sided exact
    conf_mcn = (mean_c > DELTA) & (p_mcn < 0.05)
    return dict(p_sel=float(sel.mean()), power_ci=float((sel & conf_ci).mean()),
                power_mcnemar=float((sel & conf_mcn).mean()),
                p_conf_ci=float(conf_ci.mean()), thr_sel=thr_sel)


def validate_bootstrap(m, delta_t, D, rng, trials=300, B=10000):
    """Agreement of the normal-approx CI decision with the percentile bootstrap."""
    p01, p10 = flip_probs(m["a0"], delta_t, D)
    agree = 0
    for _ in range(trials):
        dvec = []
        for k, a, q01, q10 in zip(m["n_conf"], m["a0"], p01, p10):
            b = rng.random(k) < a
            u = rng.random(k)
            c = np.where(b, u >= q10, u < q01)
            dvec.append(c.astype(int) - b.astype(int))
        dvec = np.concatenate(dvec)
        n = len(dvec); mu = dvec.mean()
        lo_n = mu - 1.959964 * dvec.std(ddof=1) / np.sqrt(n)
        idx = rng.integers(0, n, (B, n), dtype=np.int32)
        lo_b = np.percentile(dvec[idx].mean(1), 2.5)
        agree += ((mu > DELTA) & (lo_n > 0)) == ((mu > DELTA) & (lo_b > 0))
    return agree / trials


rng = np.random.default_rng(SEED)
out = {"settings": dict(rel=REL, delta=DELTA, lam_eff=LAM_EFF, eps_eff=EPS_EFF,
                        trials=NTRIALS, seed=SEED)}
for model in ["pythia-410m", "pythia-1b"]:
    m = load(model)
    N = m["n"].sum()
    eff = {"S1": np.where(m["bb"], REL * m["a0"], 0.0), "S2": REL * m["a0"]}
    pooled = {k: float((v * m["n"]).sum() / N) for k, v in eff.items()}
    D_emp = float(np.mean(m["D1"]))
    rec = dict(N=int(N), n_sel=int(m["n_sel"].sum()), n_conf=int(m["n_conf"].sum()),
               A0_sel=m["A0_sel"], Ceff=m["Ceff"], D_gamma1=m["D1"], D_emp=D_emp,
               pooled_effect=pooled, stage_a=m["stage_a"], results={})
    for D in [D_emp, 0.05, 0.10, 0.15, 0.20]:
        key = f"D={D:.3f}"
        rec["results"][key] = {s: simulate(m, eff[s], D, rng) for s in ["S1", "S2"]}
        rec["results"][key]["null"] = simulate(m, np.zeros_like(m["a0"]), D, rng)
    rec["bootstrap_agreement_S1_Demp"] = validate_bootstrap(m, eff["S1"], D_emp, rng)
    out[model] = rec
    print(f"== {model}: N={N} sel={rec['n_sel']} conf={rec['n_conf']} A0_sel={m['A0_sel']:.3f} "
          f"C_eff={m['Ceff']:.4f} D(gamma=1)={['%.3f'%x for x in m['D1']]} -> D_emp={D_emp:.3f}")
    print(f"   pooled effect: S1 (BigBench only) +{100*pooled['S1']:.2f} pt, S2 (all tasks) +{100*pooled['S2']:.2f} pt")
    print(f"   selection threshold: {100*rec['results'][f'D={D_emp:.3f}']['S1']['thr_sel']:.2f} pt")
    for key, r in rec["results"].items():
        print(f"   {key}: S1 power {r['S1']['power_ci']:.3f} (McNemar {r['S1']['power_mcnemar']:.3f}, "
              f"P(sel) {r['S1']['p_sel']:.3f}) | S2 power {r['S2']['power_ci']:.3f} (McNemar {r['S2']['power_mcnemar']:.3f}) "
              f"| null FP {r['null']['power_ci']:.4f} (McNemar {r['null']['power_mcnemar']:.4f}; P(conf|null) {r['null']['p_conf_ci']:.4f})")
    print(f"   normal-approx vs bootstrap decision agreement (S1, D_emp, 300 trials): {rec['bootstrap_agreement_S1_Demp']:.3f}")
    print("   Stage A at gamma=1:", [(b, round(100*x, 2), [round(100*c, 2) for c in ci]) for b, x, ci in m["stage_a"]])
json.dump(out, open(OUT, "w"), indent=1, default=float)
print("wrote", OUT)
