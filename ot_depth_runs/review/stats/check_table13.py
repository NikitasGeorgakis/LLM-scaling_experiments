"""Check Table 13 in tables.tex against the four sets of Stage B records.

Run with the directory containing otbli as the first argument. The table
summarises selection-half accuracy conditional on the two screened blocks.
The second row for each model uses full duplication of the same block.
This checks the stored grid, not the underlying model or task answers.
"""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import re


def check(ok, *info):
    if not ok:
        raise ValueError(" ".join(map(str, info)))


def table_rows(path):
    text = path.read_text(encoding="utf-8")
    mark = r"\label{tab:e6a}"
    check(text.count(mark) == 1, "Missing or duplicate Table 13 label")
    body = text.split(mark)[1].split(r"\end{tabular}", 1)[0].split(r"\midrule", 1)[1]
    body = body.split(r"\bottomrule", 1)[0].replace(r"\midrule", "")
    rows = [[x.strip() for x in line.split("&")] for line in body.split(r"\\") if line.strip()]
    check(len(rows) == 8 and all(len(row) == 8 for row in rows), "Unexpected Table 13 layout")
    return rows


def printed(cell, observed, context):
    """Check rounding at the exponent and precision of the printed mantissa."""
    s = cell.strip("$").replace(r"\!", "")
    if s.startswith(r"\rev{") and s.endswith("}"):
        s = s[5:-1]
    s = re.sub(r"\\times10\^\{(-?\d+)\}$", r"e\1", s)
    target = Decimal(s)
    rounded = Decimal(str(observed)).quantize(target)
    check(rounded == target, context, cell, "does not match", observed)


def select(data, context):
    """Recover the Stage A shortlist, then the best feasible Stage B accuracy."""
    a0, l0 = data["A0_sel"], data["L0"]
    ranked = sorted(data["stage_a"], key=lambda a: a["acc_gamma1"], reverse=True)
    check(sorted(a["dup_block"] for a in ranked) == [1, 2, 3], context, "Stage A blocks")
    check(ranked[1]["acc_gamma1"] > ranked[2]["acc_gamma1"], context, "Stage A cutoff tie")
    blocks = {b["dup_block"]: b for b in data["stage_b"]}
    check(len(data["stage_b"]) == 2 and set(blocks) == {a["dup_block"] for a in ranked[:2]},
          context, "Stage B shortlist")
    grid = {0, .0001, .0003, .001, .003, .01, .03, .1, .2, .5, 1}
    feasible = []
    for a in ranked[:2]:
        block = a["dup_block"]
        b = blocks[block]
        records = b["records"]
        check(len(records) == len(grid) and {float(g) for g in records} == grid,
              context, block, "gate grid")
        check(records["1.0"]["acc"] == a["acc_gamma1"], context, block, "full duplication")
        check(records["0.0"]["acc"] == a0 and records["0.0"]["loss"] == l0,
              context, block, "base measurements")
        for gate, r in records.items():
            name = f"{context}, block {block}, gate {gate}"
            check(r["gamma"] == float(gate), name, "gate")
            check(math.isclose(r["acc"] - a0, r["dacc"], rel_tol=0, abs_tol=1e-12),
                  name, "accuracy change")
            check(math.isclose(r["loss"] - l0, r["dL_raw"], rel_tol=0, abs_tol=1e-12),
                  name, "loss change")
            ok = r["dacc"] >= 0 and r["KL"] <= .05 and r["rep"] <= .05 and r["Ceff"] <= .10
            check(ok is r["feasible"], name, "feasibility flag")
            if ok:
                feasible.append((block, r))
            check(r["dacc"] <= .01, name, "gain above one percentage point")
        check(not b["retained"] and b["gamma_star"] == 0, context, block, "retention")
    check(data["gamma_star"] == 0, context, "final gate")
    best_gain = max(r["dacc"] for _, r in feasible)
    winners = [(block, r) for block, r in feasible if r["dacc"] == best_gain]
    check(len(winners) == 1, context, "ambiguous maximum")
    block, best = winners[0]
    return block, best, blocks[block]["records"]["1.0"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing otbli/")
    parser.add_argument("--tables", type=Path, help="tables.tex or the manuscript source")
    args = parser.parse_args()
    path = args.tables
    if path is None:
        path = args.root / "tables.tex"
        if not path.exists():
            path = Path(__file__).with_name("tables.tex")
    table = iter(table_rows(path))
    results = args.root / "otbli" / "results"
    for suite, subdir in [("BigBench set", ""), ("Standard suite", "results_standard_suite")]:
        for model in ["Pythia-410m", "Pythia-1b"]:
            context = f"{suite}, {model}"
            source = results / subdir / f"task_gate_{model.lower()}.json"
            data = json.loads(source.read_text(encoding="utf-8"))
            check(data["model"].split("/")[-1] == model.lower(), context, "model")
            check(len(data["tasks"]) == (14 if suite == "BigBench set" else 4), context, "tasks")
            block, best, full = select(data, context)
            for i, record in enumerate([best, full]):
                row = next(table)
                check(row[0] == (suite if not i and model == "Pythia-410m" else "") and
                      row[1] == (model if not i else ""), context, "row labels")
                check(int(row[2]) == block and float(row[3]) == record["gamma"], context, "cell")
                printed(row[4], 100 * record["dacc"], context + " accuracy change (points)")
                printed(row[5], record["dL_raw"], context + " loss change (nats)")
                printed(row[6], record["KL"], context + " KL")
                check(row[7] == ("yes" if record["feasible"] else "no"), context, "feasibility")
            print(f"{context}: block {block}, best feasible accuracy at gamma = {best['gamma']}")
    print("Table 13: all eight rows match, including rounding and feasibility.")


if __name__ == "__main__":
    main()
