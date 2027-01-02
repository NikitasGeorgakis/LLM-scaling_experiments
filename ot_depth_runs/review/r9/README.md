# R9: checks requested by an external review (December 2026)

Exploratory. R9 tests no hypothesis fixed in advance and changes no plan, code
or result of R1-R8. What is run and why: `PLAN.md`. How it was run on the
cluster: `RUNBOOK.md`.

## Status

| Item | Question | Status |
|---|---|---|
| 1 | Does the implemented barycenter depend on how the units are numbered? | run on 14 December 2026; results below |
| 2 | R8 at position 6 with a log-domain Sinkhorn; a block made of half the next block | run on 15 December 2026 (job 5335068); results below |
| 3 | KL and drift on every batch for the closest cell | run on 15 December 2026 (job 5334928); results below |
| 4 | Composition of the evaluated tokens of each pool, per tokenizer | run on 15 December 2026 on a login node; results below |

## Files

| Path (under `ot_depth_runs/`) | What |
|---|---|
| `review/r9/PLAN.md`, `RUNBOOK.md`, `EXPECTED.sha256` | plan, run instructions, hashes of the 30 files that R9 reads |
| `r9_common.py`, `r9_perm.py`, `r9_r8pos6.py`, `r9_r1b_kl.py`, `r9_pool_tokens.py` | code of items 1-4 |
| `r9_perm.sbatch`, `r9_perm_submit.sh`, `r9_r8pos6.sbatch`, `r9_r1b_kl.sbatch`, `r9_pool_tokens.sh`, `r9_inputs.sh` | job scripts and the input check |
| `test_r9.py` | CPU tests of every script against the production code, on tiny random models |
| `review/r9/INPUTS.sha256` | written on the cluster by `r9_inputs.sh` before the jobs; verified by every job |
| `runs/r9/perm/<model>/summary.json`, `diffs.npz` | item 1: results per model and per-batch loss changes |
| `logs/r9_perm_*.out` | item 1: job logs (seven: see the run record) |
| `runs/r9/r8pos6/summary.json`, `diffs.npz` | item 2: the plans, what they change in the weights, the records at every gate, and per-batch loss changes |
| `logs/r9_r8pos6_5335068.out` | item 2: job log |
| `runs/r9/r1b_kl/<tag>.json`, `<tag>_per_batch.npz` | item 3: per gate and per batch loss change, KL and drift; `C_r1b` (pool C, R1b's gate, 40 batches), `A_r1`, `D_r1`, `E_r1` (R1's gates, 25 batches) |
| `logs/r9_r1b_kl_5334928.out` | item 3: job log |
| `review/r9/pool_doc_subsets.json` | item 4: Pile subset of every document of pools C, D, E, H, and the source documents of pool A's records (re-streamed) |
| `runs/r9/pool_tokens/pool_tokens.json` | item 4: evaluated tokens per pool and tokenizer, by document, subset and batch |
| `logs/r9_pool_tokens_login.out` | item 4: log of the login-node run |
| `review/r9/analysis/` | analysis scripts and their outputs |

## Run record of item 1

- 14 December 2026: plan and code written and installed on the cluster as
  `r9_package.zip` (sha256 `9bbe866c183fa58f080bea66d189a704cb7074fd59bf0f7e2323f4bab550a3e8`).
  `test_r9.py` passed there, and `r9_inputs.sh` found the 30 inputs unchanged.
- 18:50 UTC: four jobs submitted (`r9_perm_submit.sh`). The Llama-3.2-1B job
  (5329691) completed. The other three (5329688, 5329689, 5329690) stopped
  within two minutes, before any computation: the weights of GPT-2 Large,
  Pythia-1.4b and Pythia-410m were no longer in the cache on `/scratch`, and
  the jobs run offline. Their logs are kept.
- The three models were downloaded again on the login node (Hugging Face
  snapshots `32b71b12589c2f8d625668d2335a01cac3249519`,
  `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` and
  `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`), and the same three jobs were
  submitted again with the same arguments (5333200, 5333205, 5333207;
  22:41 UTC). All completed.
- About 1.0 GPU-hours on one H100 per job.
- Software: PyTorch 2.14.1 (CUDA 12.6), Transformers 4.57.6, NumPy 2.4.6,
  SciPy 1.17.1, POT 0.9.5; float32.

The rebuilt production blocks reproduced the stored per-batch losses at
the tested positions and gates (R2 for GPT-2 Large and Pythia, R8 for
Llama-3.2-1B). Agreement on these inputs alone cannot establish
parameter-by-parameter identity of the downloaded checkpoints.

## Run record of items 2, 3 and 4

- 15 December 2026, 03:00-03:50 UTC: item 2 as one job (`sbatch r9_r8pos6.sbatch`,
  job 5335068), which verified `INPUTS.sha256` before starting. 0.82 GPU-hours
  by the script's own clock. Same software as item 1. Its results were added
  to the repository on 28 December 2026.
- 15 December 2026, 02:15-02:29 UTC: item 3 as one job (`sbatch r9_r1b_kl.sbatch`,
  job 5334928), after checking that GPT-2 Large was in the cache. The job
  verified `INPUTS.sha256` before starting. 0.22 GPU-hours by the scripts' own
  clocks (13.7 minutes for the job). Same software as item 1.
- The same night, item 4 on the login node (`bash r9_pool_tokens.sh`, run with
  `nohup`): labels by re-streaming the Pile (54 s), then token counts offline
  with the cached tokenizers of GPT-2 Large, Pythia-410m and Llama-3.2-1B at
  R8's pinned revision.

## Item 2: results

The two OT-DUS arms of R8, Llama-3.2-1B on its FineWeb-Edu selection pool
(`analysis/outputs/r8pos6_facts.txt`).

- **Reproduced exactly.** The base loss is R8's, and `otdus_released` rebuilt
  at position 6 has the state hash and the per-batch losses of R8.
- **Position 6** holds the largest reduction of `otdus_released` in R8's screen
  (9.0e-6 nats at gamma = 0.03), in a block whose plan for the down projection
  had stopped with a numerical error. On pool H it also holds the largest
  reduction of `otdus_aligned` (1.4e-4 nats at gamma = 0.1); item 2 does not
  evaluate pool H.
- **With a stable solver every plan converges.** This holds for all nine plans
  at each of the four positions where some had stopped (0, 5, 6 and 14), with
  POT's log-domain solver in float64. The fused weights change by at most
  4.6e-5 in relative norm for `otdus_released` and 8.4e-2 for `otdus_aligned`
  (down projection at position 5; 7.5e-2 at 6).
- **No verdict changes.** At position 6 with these plans both arms again
  select gamma = 0 (smallest J +0.024, as before). At every gate the loss
  change differs from R8's by at most 4.3e-8 nats for `otdus_released` and
  4.6e-5 nats (0.002 % of the base loss) for `otdus_aligned`.
- **`otdus_released` acts as half of the next block.** A block whose seven
  projections are exactly half of the next block's, with the norms of
  `otdus_released`, gives the loss changes of that arm to within 1.8e-5 nats
  (0.0008 % of the base loss) at all 150 grid points, and selects gamma = 0 at
  every position.

## Item 3: results

copy_next at position 34 of GPT-2 Large; KL and drift on every batch instead
of the first (`analysis/outputs/r1b_kl_facts.txt`).

- **Reproduced exactly.** The per-batch losses equal R1b's `final.json` and
  R1's screens (largest difference 0 at every stored gate); the first-batch KL
  and drift equal the stored values; the rebuilt candidate equals the locked
  one.
- **One batch is a noisy estimate.** Mean KL over all batches against the
  first batch: 1.3-1.8 times on pool A, 2.0 times on C, 1.0-1.3 times on E,
  0.09-0.43 times on D (its first batch is atypical). Drift: 1.05, 1.16, 0.87,
  0.56 times.
- **No verdict changes at the pre-specified price.** With all-batch KL and
  drift, J > 0 at every gate on every pool (smallest +0.0096, pool D).
  Feasibility changes only on pool D at gamma = 0.4, 0.5, 0.75 (infeasible to
  feasible), where J >= +0.026.
- **Break-even multipliers of lambda_eff move:** pool A 0.208 -> 0.187,
  D 0.101 -> 0.243, E 0.076 -> 0.079, C (out of sample) 0.142 -> 0.099, with
  wide bootstrap intervals (all quantities resampled jointly). At the
  scaling-law exchange rate for GPT-2 Large (m = 0.17) the copy would be
  retained on A and D with all-batch values, on A only with the first batch;
  never on E or out of sample.

## Item 4: results

Tokens that a screen evaluates (the first B x 8 x 1024 tokens of each pool
file, as `pack_pool` reads them), attributed to source documents and Pile
subsets (`analysis/outputs/pool_tokens_facts.txt`).

- **Labels reproduced exactly** for pools C, D, E and H by re-streaming; pool A's
  350 records matched by replaying its stream. Pool A's GPT-2 shares agree with
  the earlier count (`review/r4b/components_pool_A.json` inside
  `../r4b_r1b/r4b_r1b_results.tgz`) to within 0.02 percentage points.
- **A few documents carry each Pile pool:** 51-259 documents per pool and
  tokenizer, effective number 3-45; in 10-22 of 25 batches (22 of 40 on C)
  one document is more than half the batch. The FineWeb-Edu pools of R8: 229
  and 333 documents, effective 125 and 175.
- **The evaluated text differs from the pool's text by documents.** Pool D is
  41 % PubMed Central by GPT-2 tokens (3.7 % of its documents) and 13 % one
  Gutenberg book; pool H is 53 % one Gutenberg book (47 % with Pythia's
  tokenizer, 44 % with Llama's); pool E is 28 % GitHub, pool C 16 % arXiv.

## Item 1: what was run

At six cells (GPT-2 Large, positions 11 and 16; Pythia-1.4b, position 2;
Pythia-410m, position 5; all on pool A; Llama-3.2-1B, positions 12 and 7, on
its FineWeb-Edu selection pool) the script builds seven blocks and evaluates
each at gamma = 0.1, 0.2, 0.5 and 1 on the 25 selection batches:

| Name in the files | Block |
|---|---|
| `prod` | the barycenter as run in every screen: entropic iteration started from the index-wise average |
| `perm1`, `perm2` | the same iteration after a random renumbering of the MLP units of block i+1 (a reparameterisation that leaves the function of block i+1 unchanged) |
| `init_x1` | the same iteration started from the units of block i (a start that does not depend on the numbering) |
| `init_hard` | the same iteration started from the exact barycenter |
| `hard` | the exact barycenter: one-to-one assignment, then the matched midpoint (`hard_ot`) |
| `naive` | the index-wise average |

`init_x1_perm` and `hard_perm` (the last two after the renumbering) are built
for the invariance checks only. Attention, norms and biases are the same in
all blocks.

## Item 1: results

[check_transport.py](../stats/check_transport.py) compares Table 8 with
the recorded diagnostics. Marginal residuals describe the two plans
immediately before the last support update. The objective at the returned
support uses two separate assignments. The effect of further Sinkhorn
iterations on the measured losses remains unknown.

Numbers: `review/r9/analysis/outputs/` (`perm_facts.txt` for the summary) and
`results/R9/`.

- **The stored screens are reproduced exactly** at all six cells and four
  gates; for Llama-3.2-1B the state hash of the block equals the one R8
  stored. The exact barycenter and the average at position 11 of GPT-2 Large,
  and the average at the two Llama positions, reproduce R5 and R8.
- **The iteration does not reach the minimum of the barycenter objective.**
  Its value is 33-48 % above the minimum D^2/4, which `hard_ot` attains.
  Started from the units of block i it ends 51-54 % above; started from the
  exact barycenter it leaves it and ends 0.3-30 % above. The atoms are
  shrunk: their mean squared norm is 31-38 % of the two layers' (exact
  barycenter 54-59 %).
- **Its output depends on the numbering of the units.** After a renumbering
  the iteration reaches the same objective value (within 0.3 percentage
  points) at different atoms: the squared W2 distance between the two atom
  sets is 46-72 % of their mean squared norm, and at gamma = 1 the update of
  the inserted block differs by 31-38 % (GPT-2 Large), 17-18 % (Pythia) and
  74-79 % (Llama-3.2-1B) in relative norm. With the order-independent start
  the same renumbering changes the update by less than 2e-5, and the exact
  barycenter not at all.
- **The losses move with it.** At gamma = 0.1 the three numberings differ by
  at most 8.5e-4 nats (0.04 % of the base loss; 7-37 % of the reduction
  itself in the GPT-2 Large and Pythia cells); at gamma = 1 by up to 2.1e-2
  nats.
- **No verdict depends on it.** J > 0 in all 168 evaluations (minimum
  +0.0126). The largest feasible reduction is 0.41 % of the base loss
  (a renumbered run, Pythia-1.4b, gamma = 0.2), and the smallest shortfall is
  7.8x.
- **The exact barycenter is no better.** At gamma = 0.1 it is worse than the
  block as run in four of the six cells, better in one and indistinguishable
  in one. At position 2 of Pythia-1.4b, the barycenter's best cell on pool A,
  the exact barycenter and the index-wise average give no reduction, while
  the five entropic runs give 0.18-0.29 %.
- **Little correspondence between adjacent layers.** The exact assignment
  re-assigns at least 99.95 % of the units and lowers the mean squared
  distance between paired units by 8-16 % relative to pairing by index.
- In three cells one of the two transport plans of the last round is close to
  uniform for most atoms, and in the two Pythia cells the plans miss their row
  marginals after the 80 Sinkhorn iterations.

Every result labelled "barycenter" elsewhere in this repository is that of the
iteration as run, with the units in the order of the released checkpoints.
