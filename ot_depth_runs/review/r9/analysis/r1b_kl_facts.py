#!/usr/bin/env python3
"""R9, item 3: KL and D_rep on every batch (runs/r9/r1b_kl/).

usage: python3 -I r1b_kl_facts.py <runs/r9/r1b_kl> [<out.json>]

For every file written by r9_r1b_kl.py:
  1. integrity: the per-batch losses reproduce the stored R1b / R1 runs, and the
     first-batch KL and D_rep equal the stored single-batch values;
  2. the script's arithmetic: P, r and the bootstrap interval of P recomputed from
     <tag>_per_batch.npz;
  3. per gate: KL and D_rep, first batch against the mean of all batches;
     feasibility and J with each; break-even multiplier m* = (r - P) / c;
  4. per screen: break-even multiplier of the screen, the largest m* over
     the feasible gates with a loss reduction (first batch / all batches).
Constants are those of GateConfig (lambda_KL/eps_KL = 2, lambda_rep/eps_rep = 1,
lambda_eff/eps_eff = 0.5, lambda_gamma = 0.01; bounds 0.05, 0.05, 0.10). C_eff is
that of results/ceff.csv; J, m* and the shortfall, and their intervals, use it.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results"))
from ceff import CEFF, of  # noqa: E402

LAM_KL, LAM_REP, LAM_EFF, LAM_G = 2.0, 1.0, 0.5, 0.01
EPS_L = 1e-8
B_KL, B_REP, B_EFF = 0.05, 0.05, 0.10
# exchange rate of the scaling law of Kaplan et al. (alpha_N = 0.076; one block is 1/L of the
# non-embedding parameters) as a multiplier of lambda_eff: GPT-2 Large, and the band over five models
RATE = {m: (0.076 / n) / (LAM_EFF * CEFF[m]) for m, n in {
    "gpt2-large": 36, "pythia-410m": 24, "pythia-1b": 16, "pythia-1.4b": 24, "pythia-2.8b": 32}.items()}
M_GPT2L, M_BAND = RATE["gpt2-large"], (min(RATE.values()), max(RATE.values()))


def terms(dm, L0, kl, rep, g, ceff):
    r = -dm / (abs(L0) + EPS_L)
    P = LAM_KL * kl + LAM_REP * rep + LAM_G * g * g
    c = LAM_EFF * ceff
    return r, P, c


def intervals(d, base, kl, rep, g, ceff, seed, n):
    """Percentile bootstrap over batches, all four quantities resampled together (as r9_r1b_kl.py)."""
    idx = np.random.default_rng(seed).integers(0, base.size, size=(n, base.size))
    r, P, c = terms(d[idx].mean(1), base[idx].mean(1), kl[idx].mean(1), rep[idx].mean(1), g, ceff)
    J = P + c - r
    with np.errstate(divide="ignore", invalid="ignore"):
        short = np.where(r > 0, (P + c) / r, np.inf)

    def q(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"P": q(P), "J": q(J), "shortfall": q(short), "m_star": q((r - P) / c),
            "P_J_positive": float((J > 0).mean())}


def feasible(dm, kl, rep, ceff):
    return bool(dm <= 0 and kl <= B_KL and rep <= B_REP and ceff <= B_EFF)


def main():
    d_in = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    files = sorted(f for f in glob.glob(os.path.join(d_in, "*.json"))
                   if json.load(open(f)).get("script") == "r9_r1b_kl.py")
    if not files:
        raise SystemExit(f"no r9_r1b_kl.py outputs in {d_in}")
    facts, ok_all = {}, True
    for f in files:
        S = json.load(open(f))
        tag = S["tag"]
        Z = np.load(os.path.join(d_in, f"{tag}_per_batch.npz"))
        gam = [float(g) for g in Z["gammas"]]
        base, loss, kl, rep = Z["base"], Z["loss"], Z["kl"], Z["rep"]
        d = loss - base[None, :]
        L0, ceff, nb = float(base.mean()), of(S["model"]), base.size
        print(f"\n=== {tag}: {S['model']} {S['construction']}@{S['position']}, "
              f"{nb} batches, L0={L0:.6f}, C_eff={ceff:.4f}")

        # ---- 1. integrity ---------------------------------------------------
        ck, integ = S["checks"], {}
        if "final_base_losses_max_abs" in ck:
            integ["final_base_max_abs"] = ck["final_base_losses_max_abs"]
            integ["final_candidate_max_abs"] = ck.get("final_candidate_losses_max_abs")
            integ["KL_first_equal"] = (ck["final_KL_first_batch"]["stored"]
                                       == ck["final_KL_first_batch"]["this_run"])
            integ["rep_first_equal"] = (ck["final_rep_first_batch"]["stored"]
                                        == ck["final_rep_first_batch"]["this_run"])
        if "screen_per_batch_max_abs" in ck:
            v = ck["screen_per_batch_max_abs"]
            integ["screen_max_abs"] = max(v.values()) if v else None
            integ["screen_gammas_checked"] = len(v)
        if "summary_records" in ck:
            sr = ck["summary_records"]
            integ["records_dL_max_abs"] = max(abs(r["dL_stored"] - r["dL_this"])
                                              for r in sr.values())
            integ["records_KL_first_equal"] = all(r["KL_stored_1batch"] == r["KL_this_batch0"]
                                                  for r in sr.values())
            integ["records_rep_first_equal"] = all(r["rep_stored_1batch"] == r["rep_this_batch0"]
                                                   for r in sr.values())
            integ["records_gammas_checked"] = len(sr)
        if S.get("locked"):
            integ["locked_state_identical"] = S["locked"]["state_identical"]
        ok = all(v is True or v == 0 or (isinstance(v, (int, float)) and not isinstance(v, bool)
                                         and abs(v) < 1e-9)
                 for k, v in integ.items() if not k.endswith("_checked")
                 and v is not None)
        ok_all &= ok
        print("  integrity:", "OK" if ok else "CHECK", json.dumps(integ))

        # ---- 2.-3. per gate -------------------------------------------------
        rows, arith = {}, 0.0
        for k, g in enumerate(gam):
            dm = float(d[k].mean())
            k1, r1 = float(kl[k, 0]), float(rep[k, 0])
            ka, ra = float(kl[k].mean()), float(rep[k].mean())
            r_, P1, c = terms(dm, L0, k1, r1, g, ceff)
            _, Pa, _ = terms(dm, L0, ka, ra, g, ceff)
            R = S["rows"][f"{g}"]
            ci = intervals(d[k], base, kl[k], rep[k], g, ceff, 1000 + k, S["args"]["boot"])
            arith = max([arith, abs(R["r"] - r_), abs(R["P_all_batches"] - Pa), abs(R["P_first_batch"] - P1)]
                        + [abs(x - y) for x, y in zip(R["P_ci"], ci["P"])])
            rows[f"{g}"] = {
                "gamma": g, "dL": dm, "dL_rel_pct": 100 * dm / L0,
                "KL_first": k1, "KL_mean": ka, "KL_sd": float(kl[k].std(ddof=1)),
                "KL_ratio_mean_first": ka / k1 if k1 > 0 else None,
                "KL_max_batch": float(kl[k].max()),
                "rep_first": r1, "rep_mean": ra, "rep_ratio_mean_first": ra / r1 if r1 > 0 else None,
                "feasible_first": feasible(dm, k1, r1, ceff),
                "feasible_all": feasible(dm, ka, ra, ceff),
                "J_first": P1 + c - r_, "J_all": Pa + c - r_, "J_all_ci": ci["J"],
                "P_J_positive": ci["P_J_positive"],
                "KL_share_of_penalties_all": (LAM_KL * ka) / (Pa + c),
                "m_star_first": (r_ - P1) / c, "m_star_all": (r_ - Pa) / c,
                "m_star_all_ci": ci["m_star"],
                "shortfall_all": (Pa + c) / r_ if r_ > 0 else None,
                "shortfall_all_ci": ci["shortfall"]}
        print(f"  arithmetic: max |stored - recomputed| = {arith:.2e}")
        ok_all &= arith < 1e-9

        # ---- 4. per screen --------------------------------------------------
        def best(which):
            cand = [(R[f"m_star_{which}"], R["gamma"]) for R in rows.values()
                    if R[f"feasible_{which}"] and R["dL"] < 0]
            return max(cand) if cand else (None, None)
        mf, gf = best("first")
        ma, ga = best("all")
        flips = [R["gamma"] for R in rows.values() if R["feasible_first"] != R["feasible_all"]]
        jflip = [R["gamma"] for R in rows.values() if (R["J_first"] < 0) != (R["J_all"] < 0)]
        small = [R for R in rows.values() if R["gamma"] <= 0.1]
        large = [R for R in rows.values() if R["gamma"] >= 0.5]
        summ = {
            "n_batches": nb, "L0": L0, "Ceff": ceff, "gammas": gam,
            "break_even_first": mf, "at_gamma_first": gf,
            "break_even_all": ma, "at_gamma_all": ga,
            "feasibility_changes_at": flips, "J_sign_changes_at": jflip,
            "J_all_min": min(R["J_all"] for R in rows.values()),
            "KL_ratio_range": [min(R["KL_ratio_mean_first"] for R in rows.values()
                                   if R["KL_ratio_mean_first"]),
                               max(R["KL_ratio_mean_first"] for R in rows.values()
                                   if R["KL_ratio_mean_first"])],
            "rep_ratio_range": [min(R["rep_ratio_mean_first"] for R in rows.values()
                                    if R["rep_ratio_mean_first"]),
                                max(R["rep_ratio_mean_first"] for R in rows.values()
                                    if R["rep_ratio_mean_first"])],
            "KL_share_small_gamma_max": max((R["KL_share_of_penalties_all"] for R in small),
                                            default=None),
            "KL_share_large_gamma_min": min((R["KL_share_of_penalties_all"] for R in large),
                                            default=None),
            "J_all_large_gamma_min": min((R["J_all"] for R in large), default=None),
            "retained_at_gpt2l_rate_first": None if mf is None else mf > M_GPT2L,
            "retained_at_gpt2l_rate_all": None if ma is None else ma > M_GPT2L}
        facts[tag] = {"integrity": integ, "integrity_ok": ok, "rows": rows, "screen": summ,
                     "wallclock_s": S["wallclock_s"]}

        print(f"  {'gamma':>7} {'dL/L0 %':>9} {'KL b0':>10} {'KL all':>10} {'ratio':>6} "
              f"{'rep b0':>10} {'rep all':>10} {'J b0':>9} {'J all':>9} {'m* b0':>7} "
              f"{'m* all':>7}  m* all CI")
        for R in rows.values():
            kr = R["KL_ratio_mean_first"]
            print(f"  {R['gamma']:>7g} {R['dL_rel_pct']:>+9.4f} {R['KL_first']:>10.3e} "
                  f"{R['KL_mean']:>10.3e} {kr if kr else float('nan'):>6.2f} "
                  f"{R['rep_first']:>10.3e} {R['rep_mean']:>10.3e} {R['J_first']:>+9.5f} "
                  f"{R['J_all']:>+9.5f} {R['m_star_first']:>7.3f} {R['m_star_all']:>7.3f}  "
                  f"[{R['m_star_all_ci'][0]:.3f}, {R['m_star_all_ci'][1]:.3f}]"
                  f"{'' if R['feasible_all'] else '  (infeasible)'}")
        print(f"  screen break-even multiplier: first batch {mf} (gamma {gf}), "
              f"all batches {ma} (gamma {ga})")
        print(f"  feasibility changes at {flips}; sign of J changes at {jflip}; "
              f"KL all/first {summ['KL_ratio_range']}, D_rep all/first {summ['rep_ratio_range']}")
    if out_path:
        json.dump({"source": d_in, "files": [os.path.basename(f) for f in files],
                   "constants": {"lam_KL/eps": LAM_KL, "lam_rep/eps": LAM_REP,
                                 "lam_eff/eps": LAM_EFF, "lam_gamma": LAM_G,
                                 "m_gpt2l": M_GPT2L, "m_band": M_BAND},
                   "facts": facts}, open(out_path, "w"), indent=1)
        print(f"\n-> {out_path}")
    print("\nRESULT:", "INTEGRITY AND ARITHMETIC OK" if ok_all else "CHECK THE ITEMS ABOVE")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
