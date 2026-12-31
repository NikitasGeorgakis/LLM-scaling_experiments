# R9: checks requested by the external review of 14 December 2026

Our records date the original plan to 14 December 2026.
This is an edited reading copy. The original experimental input is
preserved at commit `542a1ca92426baacaa74092b94324a432668d95c`.
Use that revision to reproduce the jobs and check `INPUTS.sha256`.
The editorial changes do not alter the recorded experiments, outcomes
or statistical rules.

**Editorial note, 31 December 2026.** Section 2 describes the numerical
checks. Its reporting text has been edited since the run.

**Exploratory.** R9 tests no pre-specified hypothesis and changes no plan,
code or result of R1–R8. Every number below is reported whichever way it
falls. The review's page numbers refer to `Scaling_review_GR.pdf`.

## What is run

| Item | Question (review page) | Script | Where | Estimate |
|---|---|---|---|---|
| 1 | Does the implemented barycenter depend on how the units are numbered? (p. 3) | `r9_perm.py` via `r9_perm_submit.sh` | 4 GPU jobs | about 1.5 GPU-h in all |
| 2 | R8: the OT-DUS arms with a stable Sinkhorn; a block made of half the next block (p. 7) | `r9_r8pos6.py` | 1 GPU job | 1–1.5 GPU-h |
| 3 | KL and D_rep on every batch for the closest cell (pp. 2, 9) | `r9_r1b_kl.py` | 1 GPU job | under 0.3 GPU-h |
| 4 | Composition of the evaluated tokens of each pool, per tokenizer (p. 6) | `r9_pool_tokens.py` | login node | CPU, minutes |

Before any job: `r9_inputs.sh` checks that the code, pools and stored runs that
R9 reads have the hashes of the paper's repository (`EXPECTED.sha256`) and
writes `INPUTS.sha256`, which every job verifies. `test_r9.py` (CPU, tiny
random models) checks every script against the production code.

## 1. Order dependence of the barycenter

The production barycenter (otdepth.free_support_barycenter, as in every
screen) starts from the index-wise average of the two layers' units. At each
cell below, the script rebuilds that block, checks it against the stored
screen batch by batch, and builds the same algorithm after a random
relabelling of the units of block i+1 (two seeds), started from X_i, started
from the exact barycenter, the exact barycenter itself (`hard_ot`) and the
index-wise average. It reports: the exact value of objective (2) against
D²/4; atom norms and spread; marginal errors and effective number of sources
of the last plans; exact W2 between the measures of related variants; the
change of the block's update G(h) − h at γ = 1 on one batch; and ΔL, KL and
D_rep at γ = 0.1, 0.2, 0.5, 1 on the selection pool, paired with the
production block.

| Model | Positions | Pool | Stored screen used for the check |
|---|---|---|---|
| GPT-2 Large | 11, 16 | A | `runs/r2_e5_poolA` (R2) |
| Pythia-1.4b | 2 | A | `runs/r2_e2_pythia-1.4b` (R2) |
| Pythia-410m | 5 | A | `runs/r2_e2_pythia-410m` (R2) |
| Llama-3.2-1B | 12, 7 | L_sel (FineWeb-Edu) | `runs/r8/fwe_sel_ours/barycenter` (R8) |

## 2. R8: stable plans and half of the next block

Llama-3.2-1B at R8's pinned revision, R8's selection pool, the full grid.
(a) otdus_released rebuilt at position 6 and checked against R8 (state hash,
per-batch losses). (b) Every OT-DUS plan recomputed with POT's log-domain
Sinkhorn in float64 (same cost, regularisation 0.06 and iteration limit):
plans and fused weights at positions 0, 5, 6 and 14, where the released solver
stopped with a numerical error, and the two OT-DUS arms evaluated at
position 6. (c) `half_next`: the otdus_released block with each of its seven
projections replaced by one half of the next block's, the norms unchanged;
evaluated at all 15 positions and compared batch by batch with R8's
otdus_released.

## 3. KL and D_rep on every batch

copy_next at position 34 of GPT-2 Large. Pool C, γ = 0.1, 40 batches (R1b's
single evaluation, repeated with the same candidate; per-batch losses checked
against R1b's `final.json`). Pools A, D and E, every gate of R1, 25 batches
(checked against R1's screens). For each gate: loss change, KL and D_rep per
batch; J with first-batch and all-batch KL and D_rep; bootstrap intervals,
batches resampled jointly, for J, the shortfall (P + c)/r and the break-even
multiplier of λ_eff.

## 4. Composition of the evaluated tokens

Per pool (A, C, D, E, H; FineWeb-Edu L_sel and L_conf) and tokenizer (GPT-2,
Pythia, Llama-3.2): the tokens a screen evaluates, the documents they come
from, their split by Pile subset, the shares of the largest documents and the
documents of every batch. Pile subsets are recovered by re-streaming each
pool's source (`labels`, login node); for pool A the stream is replayed as in
`pool_A_components.py`. Under a tokenizer other than GPT-2's, pool A's
records are split between their source documents in proportion to GPT-2
tokens (flagged as approximate).

## Outputs

`runs/r9/perm/<model>/`, `runs/r9/r8pos6/`, `runs/r9/r1b_kl/`,
`runs/r9/pool_tokens/`, `review/r9/pool_doc_subsets.json`, logs
`logs/r9_*`. Model weights and candidate blocks are never saved.
