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

## Selection intervals

For each of the 44 R14 selections, the grid search is checked against
the position and gate in `r14_cells.json`. The source named there supplies
the base loss and the 25 paired batch differences. Their mean gives `dL`,
and resampling that same vector gives the descriptive 95% percentile
interval (10,000 draws, seed 0). The interval sign checks in
`review/stats/interval_counts.py` use the same vector.

For Pythia-410m on A, the entropic candidate at position 5 and gate 0.1
uses `r3_prereg410m_step143000`. Earlier summaries used the first available
batch vector (E2) for this interval. The R3 mean agrees with the previous
point estimate. The separate confirmation on C is unchanged.

## Reading the revised tables

The paper and the CSV files define `dL = L_gamma - L0`. Tables 1 and 7
use `100 dL / L0` (%). The selection and confirmation columns in
`ten_screens.md` show the reduction, `-100 dL / L0` (%). For the Pythia-410m
candidate above, Table 1 gives −0.070% on A and +0.041% on C. Table 7
reports the confirmation interval on C. The selection interval on A
appears in Appendix D.5 in nats.

The archived checks use the table numbers of the 28 December draft.

| Comparison | 28 December | Revised paper |
|---|---|---|
| R14 selections and confirmations | 1, 2, 9 | 1, 7 |
| R8 on FineWeb-Edu | 3 | 2 |
| GPT-2 Large reference pipeline (Appendix F.2) | 14 | 12 |

## Files

| File | What |
|---|---|
| `ceff.csv` | one row per model: parameter share, latency, `C_eff`, the latency files behind it |
| `<experiment>/<screen>.csv` | one file per screen, one row per grid point: position, gamma, `dL`, `dL` in % of `L0`, `KL`, `D_rep`, `C_eff`, `J`, feasible |
| `summary.csv` | one row per screen: gates kept, smallest `J` and smallest shortfall with their cells, the source file |
| `constructions.csv` | the 44 R14 selections on the ten screens, with their descriptive intervals in nats |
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
