# C_eff and J of every screen

Tables of every evaluated grid point, with the cost `C_eff` and the objective
`J` of the paper. `make_results.py` writes them from the stored records of the
runs; no model is evaluated.

    python3 -I results/make_results.py --check      # from ot_depth_runs/; numpy only, under a minute

Over the 130 screens and their 17,177 grid points with `gamma > 0`, no gate is
kept and no loss reduction exceeds the price of the block plus the charge on
the gate, `0.5 C_eff + 0.01 gamma^2`. `--check` prints these totals, the
smallest `J` and the smallest shortfall of each experiment.

## Definitions

    J     = dL/L0 + 0.1 KL/0.05 + 0.05 D_rep/0.05 + 0.05 C_eff/0.1 + 0.01 gamma^2      (J = 0 at gamma = 0)
    C_eff = 0.75 x (share of the block in the parameters of the expanded model)
          + 0.25 x (latency of the block, relative to the model without it)

The latency is a measurement on one H100 with batches of 8 x 1024 tokens
(`measure_latency.py`; R2 for GPT-2 Large, Pythia-410m and Pythia-1.4b,
`review/latency_extra/` for the other three models). `C_eff` belongs to the
model, because every inserted block has the size of one block of the model:

| Model | Parameter share | Latency | C_eff |
|---|---|---|---|
| GPT-2 Large | 2.48 % | 2.68 % | 0.0253 |
| Pythia-410m | 3.01 % | 3.77 % | 0.0320 |
| Pythia-1b | 4.74 % | 5.67 % | 0.0497 |
| Pythia-1.4b | 3.44 % | 3.91 % | 0.0356 |
| Pythia-2.8b | 2.76 % | 3.02 % | 0.0282 |
| Llama-3.2-1B | 4.69 % | 5.25 % | 0.0483 |

**The records of the runs** (`runs/`, `review/r1/runs/`, the `*_results.tgz`
archives and the logs) are kept as the jobs wrote them. Where they hold a `Ceff`
of their own, its latency term compares two models that both contain the block,
so it measures only timing noise and not the latency of the block. The tables
here and every analysis script take `dL`, `KL` and `D_rep` from the records and
`C_eff` from `ceff.csv`.

## Files

| File | What |
|---|---|
| `ceff.csv` | one row per model: parameter share, latency, `C_eff`, the latency files behind it |
| `<experiment>/<screen>.csv` | one file per screen, one row per grid point: position, gamma, `dL`, `dL` in % of `L0`, `KL`, `D_rep`, `C_eff`, `J`, feasible |
| `summary.csv` | one row per screen: gates kept, smallest `J` and smallest shortfall with their cells, the source file |
| `constructions.csv` | the ten screens that hold every construction: best cell of each, with its interval (the paper's Tables 1, 2 and 9, in sample) |
| `confirmation.csv` | the cells evaluated once on a confirmation pool: R1b, the loss-only cells of R8, the 44 cells of R14 |
| `pairs.csv` | R14: paired differences between the best cells of two constructions on the same batches |
| `ten_screens.md` | the ten-screen comparison as tables |
| `R9/renumbering.csv`, `R9/every_batch.csv` | R9: the barycenter with the units renumbered; `KL` and `D_rep` measured on every batch |
| `make_results.py`, `ceff.py` | the script; the module through which the analysis scripts read `ceff.csv` |

`grid` in a screen file says whether a gate is on the grid or was added at the
best positions between grid points (`refine`). The small-gate screens (E2, E3,
E4, E5, E7, T) stored `dL` and the outcome of the tolerance check, but not `KL` and
`D_rep`; their files give the lower bound of `J` without these two
non-negative terms.
