"""Post hoc grouped bootstrap, matched comparisons and cost sensitivity.
Run with Python 3.10+, NumPy, pandas and SciPy.
Run python3 grouped_checks.py ROOT, with ROOT containing ot_depth_runs/ and otbli/.
The argument can also be the supplement ZIP or the repository root.
--skip-e5 omits enumeration of the E5 group bootstrap.
All counts are conditional on these observations and analysis choices.
"""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import io
import json
from math import comb, factorial
from pathlib import Path
import tarfile
import zipfile

import numpy as np
import pandas as pd
from scipy import stats


class Data:
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path) if path.is_file() else None
        self.root = path

    def read(self, rel):
        name = "ot_depth_runs/" + rel
        return io.BytesIO(self.zip.read(name) if self.zip else (self.root / name).read_bytes())

    def csv(self, name):
        return pd.read_csv(self.read("results/" + name + ".csv"), float_precision="round_trip")


def counts(n, chunk=2048):
    """Enumerate multinomial count vectors and numbers of ordered samples.

    Unrank all (n-1)-subsets of 0..2n-2 in combinatorial number order.
    Use each subset as the bars separating n stars in n compartments.
    """
    choose = np.array([[comb(i, k) for i in range(2*n)] for k in range(n)], dtype=np.int64)
    fac = np.array([factorial(i) for i in range(n+1)], dtype=np.int64)
    total = comb(2*n-1, n-1)
    mass = 0
    for start in range(0, total, chunk):
        r = np.arange(start, min(start+chunk, total))
        mult = np.empty((len(r), n), dtype=np.int64)
        prev = np.full(len(r), 2*n-1)
        for k in range(n-1, 0, -1):
            bar = np.searchsorted(choose[k], r, side="right") - 1
            r -= choose[k, bar]
            mult[:, k] = prev - bar - 1
            prev = bar
        mult[:, 0] = prev
        ways = fac[n] // fac[mult].prod(axis=1)
        assert np.all(mult.sum(axis=1) == n) and (mult >= 0).all()
        mass += int(ways.sum())
        yield mult.astype(float), ways
    assert mass == n**n


def e5(data):
    """Lower-tail single-step max-t, as in C.2, now resampling groups for E5.
    Reverse signs so that the resampled maximum is the evidence for reductions.
    All 245 positive points participate, including infeasible points.
    """
    n = 13
    families = []
    for pool in "ADE":
        with np.load(data.read(f"runs/e5_pool{pool}/screen.npz"), allow_pickle=False) as d:
            assert d["diffs"].shape == (35, 8, 25) and d["gammas"][0] == 0
            x = -d["diffs"][:, 1:, :].reshape(245, 25).astype(float)
        for side in ("first", "last"):
            sizes = np.full(n, 2.)
            sizes[0 if side == "first" else -1] = 1.
            starts = np.r_[0, sizes.cumsum()[:-1]].astype(int)
            mu = x.mean(axis=1)
            totals = np.add.reduceat(x - mu[:, None], starts, axis=1).T
            se = np.sqrt(n/(n-1) * (totals**2).sum(axis=0)) / 25
            assert np.all(se > 0)
            z = totals / totals.std(axis=0)
            # Sort observed t statistics, then count how many a bootstrap maximum exceeds.
            families.append((pool, side, sizes, z, z*z, z*sizes[:, None],
                             np.sort(mu/se), np.zeros(len(mu)+1, dtype=np.int64)))
    print("E5, grouping all 25 batches, multinomial vectors", comb(25,12))
    for w, ways in counts(n):
        for pool, side, sizes, z, z2, zn, obs, hist in families:
            num = w @ z
            delta = num / (w @ sizes)[:, None]
            ss = w @ z2 - 2*delta*(w @ zn) + delta**2 * (w @ (sizes**2))[:, None]
            # Same negligible-variance rule as sensitivity_checks.py.
            t = np.divide(num, np.sqrt(np.maximum(ss, 0)*n/(n-1)),
                          out=np.zeros_like(num), where=ss > n*1e-12)
            indices = np.searchsorted(obs, t.max(axis=1), side="right")
            np.add.at(hist, indices, ways)
    for pool, side, *_, hist in families:
        assert hist.sum() == n**n
        adjusted = hist[:0:-1].cumsum() / n**n
        expected = {"A":(6,0),"D":(0,0),"E":(64,73)}[pool][side=="last"]
        assert sum(adjusted < .05) == expected
        if pool=="A":
            assert round(float(adjusted[0]),3)==(.045 if side=="first" else .129)
        print(pool, "singleton", side, "global p", f"{adjusted[0]:.6g}",
              "below .05", sum(adjusted < .05), "closest to .05",
              f"{adjusted[np.argmin(abs(adjusted-.05))]:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--skip-e5", action="store_true")
    args = parser.parse_args()
    data = Data(args.data)
    if not args.skip_e5:
        e5(data)
    other_checks(data)


def r14(data):
    with tarfile.open(fileobj=data.read("review/r4b_r1b/r4b_r1b_results.tgz")) as f:
        out = json.load(f.extractfile("runs/r1b_final/final.json"))
    base = np.asarray(out["base_losses"])
    fixed = np.asarray(out["per_candidate_losses"]["copy_next"]) - base
    groups = fixed.reshape(10,4).mean(axis=1)
    print("Fixed R1b % change", 100*fixed.mean()/base.mean(),
          "one-sided grouped t p, vs 0 and -0.001",
          [float(stats.ttest_1samp(groups, a, alternative="less").pvalue) for a in (0,-.001)])
    pairs = {}
    with tarfile.open(fileobj=data.read("review/r14/r14_results.tgz")) as f:
        for name in sorted(f.getnames()):
            if not name.endswith("/oos.json"):
                continue
            job = json.load(f.extractfile(name))
            with np.load(io.BytesIO(f.extractfile(name[:-5]+"_per_batch.npz").read())) as z:
                for r in job["pairs"]:
                    s,a,b = r["screen"],r["first"],r["second"]
                    x = z[s+"__"+a].astype(float) - z[s+"__"+b].astype(float)
                    assert x.shape == (40,) and abs(x.mean()-r["mean"]) < 1e-12
                    pairs[(s,a,b)] = x
    assert len(pairs) == 78
    # Retain exactly the same observed absolute effect requirement for all methods.
    keys = [k for k,v in pairs.items() if abs(v.mean()) >= .001]
    v = np.stack([pairs[k]*np.sign(pairs[k].mean()) for k in keys])
    g = v.reshape(len(v),10,4).mean(axis=2)
    z = g/g.std(axis=1,ddof=1)[:,None]
    mu = z.mean(axis=1)
    a = (z - mu[:,None]).T
    tail = np.zeros((3,len(keys)), dtype=np.int64)
    for w,freq in counts(10):
        shift = (w @ a)/10
        se2 = ((w @ (a*a))/10 - shift**2)/9
        # A constant resample is undefined for bootstrap-t. Bound its effect both ways.
        valid = se2 > 1e-14
        tail[0] += freq @ (shift <= -mu)
        tail[1] += freq @ (valid & (shift >= mu*np.sqrt(10*np.maximum(0,se2))))
        tail[2] += freq @ ~valid
    perc, stud, undefined = tail / 10**10
    for level in (.025, .025/78):
        assert np.all((stud<level) == (stud+undefined<level))
        t40 = stats.t.sf(v.mean(1)/stats.sem(v,axis=1),39)
        t10 = stats.t.sf(g.mean(1)/stats.sem(g,axis=1),9)
        assert tuple(int((x < level).sum()) for x in (perc,stud,t10)) == (
            (23,21,23) if level==.025 else (20,14,12))
        print("R14, tail",level,"percentile-10 / bootstrap-t-10 / t-40 / t-10",
              [int((x < level).sum()) for x in (perc,stud,t40,t10)])
        print("Groups, change in classification (percentile to bootstrap-t)",
              [k for k,p,t in zip(keys,perc,stud) if (p<level)!=(t<level)])
    print("Maximum undefined bootstrap-t probability",undefined.max())
    c = data.csv("confirmation").query("experiment == 'R14'")
    m = c.merge(data.csv("constructions"),on=["screen","construction"],suffixes=("_out","_in"),
                validate="one_to_one")
    assert len(m) == 44
    for name,q in m.groupby("pool_out"):
        print("Weaker relative loss change on",name, int((q.dL_pct_of_L0_out > q.dL_pct_of_L0_in).sum()),"/",len(q))
    confirmed = c[(c.dL < -.001) & (c.ci_hi < 0)]
    print("Winners meeting both loss criteria among ten comparisons")
    print(confirmed.loc[confirmed.groupby("screen").dL.idxmin(),
                        ["screen","pool","construction","position","gamma"]].to_string(index=False))


def gates(data):
    # The same archived precision as in the released screen CSVs.
    summ = data.csv("summary")
    tables = []
    for row in summ.itertuples():
        t = data.csv(row.experiment + "/" + row.screen)
        assert len(t)==row.points
        tables.append(t.assign(**{k:getattr(row,k) for k in ("model","pool","construction","revision","L0")}))
    d = pd.concat(tables,ignore_index=True)
    assert len(d)==17177 and d.J.notna().sum()==11920 and d.J_lower_bound.notna().sum()==5257
    cost = data.csv("ceff").set_index("model")
    c = d.model.map(cost.C_eff)
    assert np.isfinite(c).all()
    loss = d.dL/(d.L0+1e-8)
    compute_only = loss + .5*c
    assert int(sum(compute_only>0)) == 17175 and int(sum(compute_only<0)) == 2
    assert (compute_only+.01*d.gamma**2).min()>0
    print("Compute-only penalty. Positive scores", int(sum(compute_only>0)), "of", len(d))
    print(d.loc[compute_only<=0,["model","pool","construction","position","gamma","feasible"]].to_string(index=False))
    print("Minimum cost / observed reduction among loss-reducing points")
    print((.5*c/(-loss))[loss<0].groupby(d.construction).min().round(3))
    assert np.all((compute_only<0)==(d.dL_pct_of_L0/100+.5*d.C_eff<0))
    print("Minimum lower bound with compute and gate only", (compute_only+.01*d.gamma**2).min())
    without_timing = loss+.375*d.model.map(cost.param_share)+.01*d.gamma**2
    measured = d.J.notna()
    print("Drop latency only. Minimum score (complete) and bound (partial)",
          (without_timing+2*d.KL+d.D_rep)[measured].min(), without_timing[~measured].min())
    # No feasibility or loss-based filtering. Restrict to common gates and final checkpoints.
    sel = d[(~d.revision.str.startswith('step') | d.revision.eq('step143000')) &
            d.gamma.isin([.01,.03,.1]) & d.construction.isin(['hard_ot','barycenter','copy_next','naive'])]
    group = sel.groupby(["model","pool","position","gamma","construction"]).dL
    lo = group.min().unstack().dropna()
    hi = group.max().unstack().dropna()
    assert len(lo)==786 and lo.index.equals(hi.index)
    assert len(lo.reset_index().groupby(["model","pool"]))==10
    for arm in ("hard_ot","barycenter","copy_next"):
        low, high = lo[arm]-hi.naive, hi[arm]-lo.naive
        for g in (.01,.03,.1):
            mask = lo.index.get_level_values("gamma")==g
            assert mask.sum()==262
            assert ((low[mask]<-.001)==(high[mask]<-.001)).all()
            assert ((low[mask]>.001)==(high[mask]>.001)).all()
            wins,losses = int((high[mask]<-.001).sum()),int((low[mask]>.001).sum())
            print("Matched vs naive",arm,g,"lower / within margin / higher",wins,262-wins-losses,losses)


def other_checks(data):
    gates(data)
    r14(data)
    for model,pos in [("pythia-1.4b","2"),("pythia-410m","5")]:
        d = json.load(data.read(f"runs/r9/perm/{model}/summary.json"))
        plans = d["positions"][pos]["plans_last_round"]
        for code in ("prod", "perm1", "perm2"):
            print(model, pos, code, "row errors",
                  [round(plans[code][p]["row_marginal_maxdev"],3) for p in ("plan_i","plan_next")])
    with np.load(data.read("runs/r9/perm/gpt2-large/diffs.npz")) as z:
        j = list(z["gammas"]).index(.5)
        ids = np.random.default_rng(0).integers(0,25,(10000,25))
        for k in ("prod","perm1","perm2"):
            v = (z["diffs_p11_hard"][j] - z["diffs_p11_"+k][j])*1000
            print("R9, GPT-2/11, gate .5, hard minus entropic, 1e-3 nats", k, round(v.mean(),3),
                  np.round(np.quantile(v[ids].mean(1),[.025,.975]),3))
    # F.2 uses separate grids for Stage B and the fixed-position comparison.
    rel = "otbli/results/"
    def read_json(path):
        item = rel+path
        if data.zip:
            return json.loads(data.zip.read(item))
        return json.loads((data.root / item).read_text(encoding="utf-8"))
    stage = read_json("crosscheck/full_scale_gpt2-large.json")["stage_b"][0]
    other = read_json("gpt2_baseline_comparison/gpt2_fixed_position_baseline_comparison.json")
    ent = next(r for r in other["results"] if r["method"]=="barycenter")
    assert stage["pair"] == ent["pair"] == [12,13]
    x = {r["gamma"]:r["dL_raw"] for r in stage["records"].values() if 0<r["gamma"]<=.5}
    y = {r["gamma"]:r["dL"] for r in ent["records"] if 0<r["gamma"]<=.5}
    assert len(x)==9 and len(y)==14 and max(abs(x[k]-y[k]) for k in x)<1e-12
    assert min(x,key=x.get)==.5 and min(y,key=y.get)==.3
    assert (round(1000*min(x.values()),2),round(1000*min(y.values()),2))==(-5.54,-6.17)
    for grid in (x,y):
        print("F.2 grid size, minimizing gamma, min dL", len(grid), min(grid,key=grid.get),min(grid.values()))


if __name__ == "__main__":
    main()
