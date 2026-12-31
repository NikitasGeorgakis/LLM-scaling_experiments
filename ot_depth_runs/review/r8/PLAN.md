# R8 — Llama-3.2-1B: training-free gated insertion, OT-DUS against the paper's constructions

**Status.** Our records date the original plan to 9 December 2026.
This is an edited reading copy. The original experimental input is
preserved at commit `542a1ca92426baacaa74092b94324a432668d95c`.
Use that revision to reproduce the jobs and check `INPUTS.sha256`.
The editorial changes do not alter the recorded experiments, outcomes
or statistical rules.

## 1. Questions

- **Q1 (primary).** Does the paper's null — no gate retained under the
  objective J — hold on a modern model (grouped-query attention, SwiGLU,
  128k vocabulary, ~9T training tokens), on text crawled after its knowledge
  cutoff?
- **Q2 (secondary).** Without training and through the same gate, how does the
  construction of Cao, Wang & Aletras (OT-DUS) compare with the paper's
  barycenter, with naive averaging and with copying the next block, on the
  small model of their paper?
- **Q3 (diagnostic).** What does the OT-DUS alignment do numerically to the
  weights it fuses?

Not asked: whether OT-DUS is a good starting point for continued
pre-training, which is what Cao et al. claim. We train nothing.

## 2. Model and software

- `meta-llama/Llama-3.2-1B` (base). The revision is resolved from `main` to a
  commit sha by `prefetch_r8.py` and pinned in `review/r8/r8_manifest.json`
  before any GPU job. Jobs load that snapshot offline.
- 16 decoder layers, so 15 insertion positions i = 0..14. The new block goes
  after 0-indexed block i, between blocks i and i+1.
- float32, eager attention, `use_cache=False`, one H100 per job; TF32 off
  (PyTorch default).
- Software: the R1–R5 stack (`~/venvs/otbli`: torch 2.14.1+cu126,
  transformers 4.57.6) plus POT 0.9.5, the version Cao et al. list. If 0.9.5
  will not install, use 0.9.7.post1; its `sinkhorn_knopp` and `sinkhorn` code is
  identical to 0.9.5 (checked 2026-12-09). The versions used are recorded in
  every `run_meta.json`.

## 3. Data

- **Primary pools.** FineWeb-Edu (`HuggingFaceFW/fineweb-edu`), dump
  `CC-MAIN-2024-51`, crawled in December 2024. Llama 3.2's stated knowledge
  cutoff is December 2023. Cao et al. continue pre-training on this dump.
  - Revision resolved and recorded by `make_pools_r8.py`.
  - Reading order: the dump's parquet files in lexicographic order, rows in
    file order.
  - Documents shorter than 200 characters are skipped.
  - The first 1,500 documents form `L_sel`; the next 1,500 form `L_conf`.
    The two pools are disjoint by construction.
  - The sha256 of each pool goes into `pools_r8/manifest.json` and
    `review/r8/INPUTS.sha256` before any GPU job.
- **Packing.** `otdepth.pack_pool`, unchanged:
  - documents in pool order, no BOS, EOS between documents;
  - sequences of 1,024 tokens, 8 per batch;
  - 25 batches from `L_sel`, 40 from `L_conf`.
- **Caveat.** A post-cutoff crawl does not mean post-cutoff content. Pages may
  also appear in earlier crawls. We do not deduplicate against earlier dumps.
- **Exploratory pool.** Pile validation `pools_heldout/H_sel.jsonl`
  (sha256 49cfa7352d9dd336…, used in R4/R4b), 25 batches. It is used only for
  comparability with the paper's other models; nothing on it is confirmed.

## 4. Arms

Every arm is training-free and is inserted through the paper's gate:

  G_{m,γ}(h) = h + γ (G_m(h) − h)    (`otdepth.GatedBlock`)

1. **`otdus_released`** — a line-by-line port of `average_weight_ot` from the
   code released with Cao et al. (github.com/voalmciaf/OpT-DeUS, commit
   930c5d8, `Model/OT-DUS.py`, Apache-2.0). It runs **without** the final
   zero-initialisation of `o_proj` and `down_proj`.
   - Plans: POT `ot.sinkhorn`, reg 0.06, numItermax 10,000, cost
     `torch.cdist` (Euclidean), uniform marginals.
   - Alignment and fusion: W1 ← Tᵀ W1, then fused = (W1 + W2)/2.
   - q, k, v and o rows are aligned independently.
   - Post-attention norm: through ½(T_o + I).
   - Gate and up: input map T_o, then their own plans.
   - This is an ablation of the released implementation. For gate and up
     the cost is computed after the input mapping. The separate
     [Algorithm 1 initialization](../../otdus/README.md) uses the
     original row costs at line 4 and includes zeroing at line 11.
     For exact uniform marginals each column of an n by n plan sums
     to 1/n. V5 records what the solver actually produced.
   - Plans are computed on the GPU in float32. The released script runs on the
     CPU; V5b compares the two at one position.
2. **`otdus_aligned`** — our variant, using the column projection
   B = T diag(1/colsum T). Q, K, V, O and down share plans with the
   released arm. Gate and up plans are recomputed after the input map.
   - This is the OT-fusion normalisation T diag(1/β) (Singh & Jaggi 2020),
     using the plan's realised column marginal. The two are identical when
     Sinkhorn has converged.
   - A zero-mass column falls back to the identity column. The count of such
     columns is reported.
   - It is our variant, labelled as such. It is not the authors' method.
3. **`barycenter`** — the paper's construction.
   - Method: `otdepth.free_support_barycenter` (η = 0.05 on the mean-normalised
     squared cost, 25 rounds, 80 log-domain Sinkhorn iterations, τ = ½).
   - Inputs: the coupled SwiGLU unit descriptors [gate_r, up_r, down_{:,r}].
   - Gauge fix (paper Section 3.6, remark (i); identical to
     `otbli.atomize.mlp_atoms(gauge_fix=True)`): ‖up_r‖ = 1, with the scale
     folded into down_r.
   - All other tensors are interpolated linearly at τ = ½.
4. **`naive`** — the plain average of every tensor of the two neighbours.
5. **`copy_next`** — a duplicate of block i+1.

**Check only (not screened).** `otdus_zero` is arm 1 followed by the released
zero-initialisation. Its block is the identity map, so inserting it reproduces
the base model at every γ for finite activations in exact arithmetic.
V2 checked one insertion at a time at γ = 1.

## 5. Protocol

The protocol is the paper's, unchanged, with the code from `otdepth.py`.

- **Grid.** `FULL_GRID` = {0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2,
  0.5, 1}.
- **Measurements at each (arm, position, γ).**
  - Per-batch loss change on the 25 selection batches.
  - KL to the base model on 1 probe batch.
  - Representation drift D_rep.
  - C_eff: parameters plus measured latency, ω = ¼ each.
- **Selection rule.** `otdepth.select_gamma`, unchanged:
  - J with the constants of `otbli.config.GateConfig`;
  - feasibility: ΔL ≤ 0, KL ≤ 0.05, D_rep ≤ 0.05, C_eff ≤ 0.1;
  - smallest-γ tie-break;
  - materiality δ = 1e-3 nats.
- **Screen.** Every arm at every position: 5 × 15 = 75 cells, each with 10
  non-zero γ.
- **Refinement.** Per arm, at R = the top 3 positions by constrained
  loss-only ΔL (defined below) ∪ {the J-best position, if any}:
  - evaluate `REFINE_GRID` ∪ {0, γ*_i};
  - select with `select_gamma` on the refinement records, as in R1/R2.
- **Constrained loss-only selection (secondary).** Over every evaluated cell
  (screen and refinement) with KL ≤ 0.05, D_rep ≤ 0.05 and C_eff ≤ 0.1, take
  the most negative mean ΔL.
  - Ties go to the smaller γ, then to the smaller i.
  - If no such cell has ΔL < 0, the arm's gate is 0.
  - The selected cell is locked: state dict saved, sha256 recorded.
- **Determinism.** Each job first builds every arm twice at its first
  position. If the two state-dict hashes differ, the job stops. Refinement
  and locking rebuild their candidates and compare hashes again; any mismatch
  is recorded in `summary.json`.

## 6. Outcomes

### Primary

**P1.** The number of (arm, position) cells with γ* > 0 under J on `L_sel`,
in the screen and in the refinement.

- **Prediction, made now: 0 for every arm.**
  - One Llama-3.2-1B block is about 4.9% of the parameters (61M of 1.24B).
  - The cost term λ_eff·C_eff/ε_eff alone is therefore about 0.02–0.025
    (0.018 with zero measured latency). At small γ, J < 0 then needs a loss
    reduction of about 2–2.5% of L0.
  - The largest training-free reduction in the paper is 2.2%, at γ = 1, where
    KL and D_rep add further cost.
- **If a refined gate is retained (γ_ref > 0):**
  - The locked confirmation on `L_conf` uses the paper's rule: 40 batches,
    10,000 resamples.
  - The cell is confirmed if and only if the 95% CI upper bound is below 0
    and the cell is feasible on `L_conf`.
  - It is reported whichever arm it belongs to.

### Secondary

- **S1.** Per arm, the constrained loss-only best on `L_sel`:
  - (i, γ), ΔL, ΔL/L0 and a 95% CI (2,000 resamples);
  - the break-even shortfall, as in the paper's Fig. 3;
  - the best cell in the top half (i = 7..14, where Cao et al. insert).
- **S2.** Out of sample. Each arm's locked loss-only cell is evaluated
  unchanged on `L_conf` (40 batches):
  - ΔL with a 95% CI (10,000 resamples, seed 7) and a one-sided t-test;
  - ΔL at γ = 1 at the same position.
  - Paired between-arm differences use the same 40 batches (10,000
    resamples). The primary contrasts are:
    - barycenter − otdus_released;
    - copy_next − otdus_released;
    - otdus_aligned − otdus_released.
- **S3.** Full-strength harm: ΔL/L0 and KL at γ = 1 for every arm and
  position, summarised over all positions and over the top half.
- **S4.** OT-DUS plan and fusion diagnostics (V5).

### Exploratory

S1 and S3 on Pile `H_sel`, for all five arms, with no refinement, locking or
confirmation.

## 7. Interpretation rules (fixed now)

- **The null replicates** if P1 = 0 in every arm. The sentence for the paper:
  "On Llama-3.2-1B no construction — including the OT-DUS alignment applied
  without training — retains a gate under J."
- **The null fails** if a cell is confirmed under P1. It is then reported as a
  positive result on Llama-3.2-1B for that arm. A retained but unconfirmed
  cell is reported as a selection-pool effect.
- **Construction differences (S2), out of sample only.** Results on `L_sel`
  are descriptive.
  - A is better than B if the paired 95% CI of (d_A − d_B) lies below 0 and
    |mean| ≥ δ = 1e-3 nats.
  - A is worse if the CI lies above 0 and |mean| ≥ δ.
  - Otherwise there is no material difference.
- **Scope.** The OT-DUS comparison concerns the training-free starting point
  only. Whatever S2 shows, it says nothing about OT-DUS after continued
  pre-training.
- **Q3.**
  - The 1/n scaling is reported as a property of the algorithm as written and
    released, with the V5 numbers.
  - If `otdus_aligned` and `otdus_released` differ materially (S2), both are
    reported.

## 8. Checks (each must pass before results are used)

- **V0.** The model and tokenizer are the expected ones: shapes, vocabulary,
  tied embeddings, EOS 128001.
- **V1.** γ = 0 is bit-exact (max |Δlogit| = 0) for every arm: in the
  preflight at position 7, and in every screen job at its first position.
- **V2.** `otdus_zero` inserted at γ = 1 gives logits bit-identical to the
  base model, at all 15 positions.
- **V3.** The block list and `config.num_hidden_layers` are restored after
  every insertion. This is asserted.
- **D.** Every arm rebuilt from scratch gives an identical state-dict hash.
  This is checked in the preflight at position 7 and at the start of every
  screen job.
- **V4.** The gauge fix preserves the function (relative change ≤ 1e-5) and
  gives ‖up_r‖ = 1 (deviation ≤ 1e-5).
- **V5.** OT-DUS diagnostics are recorded for every position and tensor:
  - plans: iterations, POT warnings, marginal errors, kernel underflow;
  - fusion: ‖aligned W1‖/‖W1‖, ‖fused‖/‖W2‖, cos(fused, W2).
- **V5b.** At position 7, CPU and GPU plans are compared through the fused
  weights. This is informational.
- **V6.** L0 on `L_sel` agrees across jobs to 1e-6.
- **CPU tests.** `test_r8.py` passes on the login node before any GPU job.
  - P1 there checks the port against the verbatim released functions
    (`torch.equal`).
  - P2 checks the 1/n relation.

A failed check stops the experiment. The fix goes to Section 11.

## 9. Budget

The preflight measures the forward time and prints a projection. The plan
assumes about 0.5 s per batch of 8 × 1,024 tokens.

| Job | Contents | Expected GPU time |
|---|---|---|
| preflight | V0–V5b | 0.5 h |
| screen, OT-DUS arms | 2 arms × 15 positions, plus refinement | 1.5 h |
| screen, paper arms | 3 arms × 15 positions, plus refinement | 2.2 h |
| out of sample | 5 arms, 40 batches | 0.2 h |
| **total primary** | | **≈ 4.4 GPU-h** |
| exploratory Pile | 5 arms × 15 positions | 3 h |

## 10. What goes into the paper

- One paragraph in "Relation to optimal-transport depth up-scaling":
  - P1, S2 and S3 in one sentence each;
  - the V2 identity (OT-DUS with zero-init equals our γ = 0 fallback);
  - the Q3 diagnostic on transport weights.
- One appendix table: S1–S3 per arm.
- The figure `r8_positions_primary.pdf`, if space allows.
- In Limitations: the post-cutoff caveat, and the fact that we insert single
  blocks while Cao et al. insert eight at once.

## 11. Amendments (append only; date, reason, effect)

31 December 2026. Edited the reporting text for Q3 and clarified the
implementation of the two R8 ablations in this reading copy. The original
plan and input hashes remain available at the revision above.
