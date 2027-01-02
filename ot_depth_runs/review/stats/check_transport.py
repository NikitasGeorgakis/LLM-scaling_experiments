"""Recompute the D.6 and E summaries from stored diagnostics, without running models.

Usage: python3 check_transport.py PATH_TO_OT_DEPTH_RUNS [--tables TABLES]
Requires Python 3 and NumPy. Files under the supplied directory are read only.
"""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def check_table8(root, sites, table):
    """Check all numerical cells of Table 8 against R9 and the model costs."""
    import csv
    import re
    # Compare against the actual printed precision, including both permutations.
    body = table.read_text(encoding="utf-8").split(r"\label{tab:order}",1)[1]
    body = body.split(r"\end{tabular}",1)[0].split("Position &",1)[1]
    rows = []
    for line in ("Position &"+body).splitlines():
        if line.count("&") == 6:
            rows.append([re.findall(r"[+-]?\d+(?:\.\d+)?",a) for a in line.split("&")[1:]])
    with (root/"results/ceff.csv").open() as f:
        costs = {r["model"].lower():float(r["C_eff"]) for r in csv.DictReader(f)}
    base = root/"runs/r9/perm"
    largest_col = 0.
    largest_mass = 0.
    total = 0
    for i,(name,p) in enumerate(sites):
        d = read(base/name/"summary.json")
        x = d["positions"][str(p)]
        assert d["args"]["tau"] == .5 and d["args"]["bary_eta"] == .05
        assert d["args"]["cost_norm"] == "mean" and x["instrumented_equals_production"]
        for plan in x["plans_last_round"]["prod"].values():
            largest_col = max(largest_col, plan["col_marginal_maxdev"])
            largest_mass = max(largest_mass, abs(plan["mass"] - 1))
        m = x["units"]
        true = [[p],[m],[100*x["hard_rematched_frac"]],[100*(x["D2"]/x["index_coupling_D2"]-1)]]
        for k in ("prod","perm1","init_x1","init_hard"):
            a = x["exact_objective"][k]
            F = (a["W2sq_to_i"]+a["W2sq_to_next"])/2
            assert np.isclose(F,a["objective"],atol=1e-14,rtol=0)
            true.append([100*(4*F/x["D2"]-1)])
        for k in ("prod","hard"):
            true.append([100*x["geometry"][k]["mean_sq_norm_ratio"]])
        pairs = ["perm1~prod","perm2~prod"]
        true.append([100*x["W2sq_between"][k]["rel_to_mean_sq_norm"] for k in pairs])
        true.append([100*x["update_rel_diff_gamma1"][k] for k in pairs])
        arms = ("prod","perm1","perm2","init_x1","init_hard","hard","naive")
        scores = []
        gain = {}
        with np.load(base/name/"diffs.npz") as batch:
            assert list(batch["gammas"]) == [.1,.2,.5,1.]
            for k in arms:
                diffs = batch[f"diffs_p{p}_{k}"].astype(float)
                assert diffs.shape == (4,25)
                for g,val in zip(batch["gammas"],diffs.mean(1)):
                    rec = x["records"][k][str(float(g))]
                    assert abs(rec["dL_raw"] - val) < 1e-11
                    gain[k,g] = val
                    scores.append(val/(d["L0"]+1e-8)+2*rec["KL"]+rec["rep"]+.5*costs[name]+.01*g**2)
        assert len(scores)==28 and min(scores)>0
        true.extend([[1000*gain[k,.1]] for k in arms])
        true.extend([[100*gain[k,1.]/d["L0"]] for k in arms if k not in ("init_x1","init_hard")])
        true.extend([[1000*min(scores)], [500*costs[name]]])
        assert len(rows)==len(true)
        for j,(row,computed) in enumerate(zip(rows,true)):
            assert len(row[i])==len(computed)
            for printed,n in zip(row[i],computed):
                digits = len(printed.partition(".")[2])
                assert abs(float(printed)-n) <= .5*10**(-digits)+1e-13,(name,p,j,printed,n)
                total+=1
    assert round(largest_col*1e5,2)==1.23 and largest_mass < 5e-7
    print(f"Table 8: {total} numerical entries agree, 168 positive scores.")
    print("Maximum relative column residual, maximum total-mass deviation:",
          largest_col, largest_mass)


def check_r9(root, table):
    base = root / "runs/r9/perm"
    sites = [("gpt2-large", 11), ("gpt2-large", 16), ("pythia-1.4b", 2),
             ("pythia-410m", 5), ("llama-3.2-1b", 12), ("llama-3.2-1b", 7)]
    check_table8(root, sites, table)
    errors, counts, lower = [], [], []
    print("D.6    Row errors (layer i, layer i+1) for prod, perm1 and perm2")
    print("       followed by prod median source counts and objective increase bound (%)")
    for model, p in sites:
        data = read(base / model / "summary.json")
        x = data["positions"][str(p)]
        assert data["args"]["bary_iters"] == 80 and data["args"]["bary_rounds"] == 25
        assert data["gammas"] == [0.1, 0.2, 0.5, 1.0]
        assert len(x["reproduces_reference"]) == 4
        assert all(g["max_abs_diff"] == 0 for g in x["reproduces_reference"].values())
        plans = x["plans_last_round"]
        keys = ("plan_i", "plan_next")
        # row_marginal_maxdev is max_a |m sum_b T_ab - 1| in r9_perm.py.
        err = [[plans[k][j]["row_marginal_maxdev"] for j in keys]
               for k in ("prod", "perm1", "perm2")]
        eff = [plans["prod"][j]["eff_sources_median"] for j in keys]
        # Pairing each initial midpoint with its endpoints gives F_0 <= C_id / 4.
        bound = 100 * (4 * x["exact_objective"]["prod"]["objective"]
                       / x["index_coupling_D2"] - 1)
        errors.append(err)
        counts.append(eff)
        lower.append(bound)
        print(f"{model:14} {p:2d}", *[f"({a:.6f}, {b:.6f})" for a, b in err],
              f"({eff[0]:.3f}, {eff[1]:.3f})  {bound:.3f}")
    errors = np.array(errors)
    np.testing.assert_allclose(errors[2:4, 0], [[1.505312, .600004], [1., .429639]], atol=1e-6)
    assert errors[[0, 1, 4, 5], 0].max() < .02
    np.testing.assert_allclose(errors[0, 1:, 0], [.021082, .024111], atol=1e-6)
    np.testing.assert_allclose(counts[2:5], [[1.017, 4766.685], [1.022, 2459.385],
                                            [5582.251, 1.035]], atol=.001)
    np.testing.assert_array_equal(np.round(lower, 1), [19.1, 23., 22.3, 19.3, 26.9, 31.3])

    # Compare each stored batch, not just its mean. R5 only covers GPT-2 position 11.
    with tarfile.open(root / "review/r345/r345_results.tgz") as archive, \
            np.load(base / "gpt2-large/diffs.npz") as gpt:
        for old, new in [("barycenter", "prod"), ("hard_ot", "hard"), ("naive", "naive")]:
            stem = "runs/r5_locked_gpt2/"
            grid = json.load(archive.extractfile(stem + f"records_{old}.json"))["grid"]
            arr = np.load(io.BytesIO(archive.extractfile(stem + f"diffs_{old}.npy").read()))
            np.testing.assert_array_equal(arr[[grid.index(g) for g in gpt["gammas"]]],
                                          gpt[f"diffs_p11_{new}"])
    with np.load(root / "runs/r8/fwe_sel_ours/naive/screen.npz") as prev, \
            np.load(base / "llama-3.2-1b/diffs.npz") as llama:
        for p in (7, 12):
            batch = prev["diffs"][prev["positions"].tolist().index(p)]
            gates = [prev["gammas"].tolist().index(g) for g in llama["gammas"]]
            np.testing.assert_array_equal(batch[gates], llama[f"diffs_p{p}_naive"])
    print("R5 vs R9 at GPT-2/11 and R8 naive vs R9 at Llama/7,12 agree batch by batch.")


def check_r8(root):
    data = read(root / "runs/r8/fwe_sel_otdus/otdus_diagnostics.json")
    assert set(data) == {str(p) for p in range(15)}
    stops = {}
    limits = []
    for p, x in data.items():
        fallback = x["aligned"]["_identity_fallback_columns"]
        for key, plan in x["plans"].items():
            if plan["numerical_error_break"]:
                assert plan["niter"] == 0 and plan["zero_cols"] > 0
            else:
                assert max(plan["row_marginal_maxdev"], plan["col_marginal_maxdev"]) < 1e-5
            if plan["not_converged"]:
                limits.append(key)
            if plan["zero_cols"] and not key.endswith("|released"):
                assert fallback[key.split("|")[0]] == plan["zero_cols"]
                stops[int(p), key.split(".")[1]] = plan["zero_cols"]
    assert stops == {(0, "gate_proj"): 2, (0, "up_proj"): 1, (5, "down_proj"): 1,
                     (6, "down_proj"): 1, (14, "gate_proj"): 3, (14, "up_proj"): 1}
    assert sorted(limits) == ["self_attn.k_proj.weight|shared"]*5 + ["self_attn.v_proj.weight|shared"]*8
    print("Aligned zero columns (position, projection):", stops, "total", sum(stops.values()))
    print("Iteration limits reached for 5 key plans and 8 value plans.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ot_depth_runs", type=Path)
    parser.add_argument("--tables", type=Path, help="tables.tex or the manuscript source")
    args = parser.parse_args()
    root = args.ot_depth_runs
    table = args.tables
    if table is None:
        here = Path(__file__).resolve().parent
        options = [here / "tables.tex", here.parent / "tables.tex",
                   here.parent / "main_tmlr_skeleton.tex"]
        table = next((p for p in options if p.is_file()), None)
        if table is None:
            parser.error("Provide the table source with --tables")
    check_r9(root, table)
    check_r8(root)
    print("All checks passed.")
