# R1b analysis plan: fixed-gamma, loss-only confirmation of copy_next at (F35,F36)

Written and committed 2026-11-17, **before** the candidate file is built and
before any evaluation on the confirmation pool. This is a **secondary,
loss-only analysis outside the selection objective J**. It is not a selection
by J (J returns gamma* = 0 for this cell in R1) and it does not change any
verdict of the protocol. Its result is reported whichever way it falls.

## The single test

| Item | Fixed value |
|---|---|
| Model | `gpt2-large` (openai-community/gpt2-large), final weights |
| Construction | `copy_next` (copy of block F36) |
| Position | `i = 34` (0-indexed left block; inserted between F35 and F36) |
| Gate | **gamma = 0.1, fixed in advance**; no grid, no refinement, no tuning |
| Pool | `pools/C_final.jsonl` (sha256 `22937885eae14a9d...`), 40 batches of 8 x 1024 tokens |
| Statistic | mean paired per-batch loss difference dL = L(gamma=0.1) - L(0) over the 40 batches |
| Interval | 95% percentile bootstrap over batches, 10,000 resamples (`run_final_pool.py`: `od.boot_ci(d, 10000, seed=11)`) |
| Materiality | delta = 1e-3 nats (as in the protocol) |

**Confirmed** if and only if both hold:

1. dL < -delta, i.e. dL < -1e-3 nats, and
2. the upper end of the 95% CI is < 0.

Otherwise the result is **not confirmed**. Exactly one evaluation is run. If
the job fails for a technical reason, the identical command is re-run. Nothing
about the test changes after this commit.

The decision is read from `runs/r1b_final/final.json`, fields `results[0].dL`
and `results[0].ci_hi`. The `confirmed` field that `run_final_pool.py` writes
is **not** this rule: it is `ci_hi < 0 and feasible`, with `feasible` from the
KL/representation/efficiency bounds. It is reported alongside, as recorded,
together with KL, rep, the one-sided t-test p-value and `p_holm`. With a
single candidate, Holm does not change p.

## Why this cell and this gamma

The candidate and gamma were chosen **after** seeing the selection-pool data,
which is why this is labelled secondary and is evaluated on a pool that has
not been used to evaluate any candidate.

R1 (job 4974696; `review/r1/`) screened copy_next at i=34 on the full grid on
three disjoint selection pools of 25 batches. At gamma = 0.1, the 95%
bootstrap CI of the mean dL excludes 0 in all three, and the mean dL is below
-delta in all three:

| Pool (sha256) | mean dL at gamma=0.1 | 95% CI (2,000 resamples, run_screen seed) | 95% CI (10,000, seed 11) |
|---|---|---|---|
| A (`f252518f...`) | -1.240e-2 | [-1.885e-2, -7.03e-3] | [-1.909e-2, -6.81e-3] |
| D (`55bb6091...`) | -1.070e-2 | [-2.164e-2, -4.20e-3] | [-2.226e-2, -4.04e-3] |
| E (`0d44ee08...`) | -5.80e-3 | [-9.14e-3, -2.90e-3] | [-9.21e-3, -2.99e-3] |

(Recomputed from `review/r1/runs/r1_copy_next_p34_{A,D,E}/screen.npz` with
`od.boot_ci`.) Under J the retained gate is gamma* = 0 in all three pools
(C_eff = 0.0186 at every gamma > 0 is part of J), which is why this is a
loss-only question.

gamma = 0.1 is the largest grid value at which the loss reduction is
monotone and replicates in all three pools. At larger gamma the pools
disagree (pool E: mean dL -2.1e-3 at 0.5 and +3.1e-2 at 1.0).

R2 did not re-screen this cell (it was excluded there as covered by R1). R4b
(`r4b_gpt2_H.sbatch`) screens copy_next at i=34 on the held-out pool H_sel.
That is a separate screen; its result does not alter this plan.

## The confirmation pool has not been used for any candidate

`pools/C_final.jsonl` (3000 Pile train documents, unshuffled stream, positions
900-3955; disjoint by construction from D, E, G and checked against A/B in R7)
has been used once, in R5 (job 4979310, `runs/r5_e1_final/final.json`). That
run matched **no** candidate file (`results: []`) and computed only the base
losses: L0 = 2.749915 over the same 40 batches. No inserted block has been
evaluated on it.

Integrity check: packing is deterministic, so the R1b run must report the same
L0 = 2.749915 on C_final. A different L0 means a different pool or packing,
and the run is not interpreted.

## Procedure (files in the R1b package)

1. `lock_fixed.py`: builds copy_next at i=34 exactly as `run_screen.py` does
   (`od.build_candidate(model, 34, "copy_next", tau=0.5, seed=0)`, i.e. a copy
   of F36), and saves it with `od.save_locked` at gamma = 0.1 to
   `runs/r1b_locked/copy_next.pt`, with
   `selected_by = "pre-specified loss-only secondary analysis (review/r1b/PLAN.md), not J"`.
   It does not evaluate anything, and refuses to overwrite an existing file.
2. `run_final_pool.py --model-key gpt2-large --pool pools/C_final.jsonl
   --n-batches 40 --candidates "runs/r1b_locked/*.pt" --device cuda
   --out runs/r1b_final` (single evaluation, 10,000 bootstrap resamples).

Both steps run in `r1b.sbatch`.

## Reporting

The paper reports dL, the 95% CI, the decision under the rule above, KL, rep,
p (one-sided t), the L0 check and the job id, labelled as a pre-specified
loss-only secondary analysis outside J. This applies whether or not the test
confirms.
