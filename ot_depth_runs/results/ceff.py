"""C_eff of each model, from ceff.csv, for the scripts that recompute J from the stored records.

    sys.path.insert(0, <ot_depth_runs/results>)
    from ceff import CEFF, with_ceff
    s = with_ceff(json.load(open("summary.json")))

The records store the C_eff that the jobs computed while they ran, whose latency term measures only timing
noise, not the latency of the block; with_ceff puts the value of the model in its place. At gamma = 0 there is no block and C_eff = 0."""
import csv
import os

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ceff.csv"), newline="") as f:
    ROWS = {r["model"]: {k: float(r[k]) for k in ("param_share", "latency", "C_eff")} for r in csv.DictReader(f)}
CEFF = {m: r["C_eff"] for m, r in ROWS.items()}


def of(model):
    """C_eff of a model given by its key or its Hugging Face name; None if it is not in ceff.csv."""
    return CEFF.get(model.split("/")[-1])


def with_ceff(s, model=None):
    """Sets Ceff in every per-gamma record of a loaded result file, in place, and returns the file.
    A file of a model that is not in ceff.csv is returned as it is."""
    value = of(model or s.get("model") or s["model_key"])
    if value is None:
        return s

    def visit(o):
        if isinstance(o, dict):
            if "Ceff" in o and "gamma" in o:
                o["Ceff"] = value if o["gamma"] > 0 else 0.0
            for v in o.values():
                visit(v)
        elif isinstance(o, list):
            for v in o:
                visit(v)

    visit(s)
    return s
