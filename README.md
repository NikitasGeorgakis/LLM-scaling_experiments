# OT-BLI: training-free layer insertion with an exact fallback

Code, SLURM scripts, logs, results and provenance for the paper
*Training-Free Depth Up-Scaling with an Exact Fallback:
Optimal-Transport Barycentric Layer Insertion*
(N. Georgakis, EPFL; manuscript in preparation).

The paper asks whether a pretrained language model can be made deeper,
without any training, by inserting a new block between two adjacent frozen
ones. The residual gate is
`G_{m,gamma}(h) = (1 - gamma) h + gamma G_m(h)`. At `gamma = 0`
the map is the identity in exact arithmetic. Deployment at zero omits the
inserted block. The screening wrapper evaluates its update even at zero,
so non-finite values can propagate. The `torch.equal` check in
`run_screen.py` covers the logits on the first batch for `copy_next`
at the first screened position.

For loss screens, `ΔL = L_inserted − L_base` in nats per token.
At each position the rule minimises `J` over feasible gates including
zero, breaking ties in favour of the smaller gate. Feasibility requires
`ΔL ≤ 0` and bounds on KL, representation drift and cost
(`GateConfig` in `otbli/otbli/config.py`). A positive winner is retained
only if `ΔL < −0.001`. The protocol then calls for a single evaluation on
a separate pool. Fixed-gate and loss-only evaluations are reported
separately. The GPT-2 reference caches A and B cover disjoint token
ranges, but one source document spans their boundary. The padded files
also contain two records in common.

## Start here

| To | Go to |
|---|---|
| see the numbers | `ot_depth_runs/results/`: one table per screen, a summary and the comparison of the constructions |
| find what stands behind a result of the paper | *Where each result lives*, below |
| recompute the numbers without a GPU | *Reproducing*, below |
| read or run the code | `ot_depth_runs/README.md` (extended pipeline), `otbli/README.md` (reference pipeline), `pythia_code/README.md` (a third implementation) |
| read the analysis plans | `ot_depth_runs/preregistration_trajectory.md` and the `PLAN.md` files under `ot_depth_runs/review/` |

The folders `runs/`, `logs/` and `review/` keep what the jobs wrote, failed jobs
included. They are the record behind the tables and are not needed to follow the
paper.

## Checks on the reference pipeline

The historical six-construction GPT-2 comparison reused selection drift
in its confirmation field. New evaluations measure confirmation drift
separately. The archived paired losses and KL values are unchanged.
[Appendix F checks](otbli/README.md#gpt-2-comparison-and-confirmation-drift)
distinguish the archived flag from the loss criteria used in the paper.
[Statistical checks](ot_depth_runs/review/stats/README.md) cover the
sensitivity to bootstrap seeds in F.2 and the sorted question order
in the fixed-seed simulation in F.3.

## OT-DUS initialization

The [implementation and tests](ot_depth_runs/otdus/README.md) follow Table 1,
Algorithm 1 and Appendix A of [Cao et al. (2026)](https://aclanthology.org/2026.findings-emnlp.520.pdf).
For a 16-layer Llama, insert eight blocks after original layers 8 through 15
(one-based). Compute the cost from the original rows before applying the
input map. Fuse using uniform-marginal couplings, then zero the attention
output and MLP down projections. For finite activations the eight new
blocks are identities in exact arithmetic at initialization.

A small random Llama test checks all eight insertions together. The archived
pretrained R8 V2 check tested one insertion at a time with zeroing restored
to the released fusion. Its logits matched the base at 15/15 positions on
the two checked sequences. No trained 24-layer result is inferred here.

## Results in brief

- **No positive gate was retained under `J`.** The extended pipeline
  recorded 17,177 positive-gate evaluations across 130 result files
  (14,479 distinct keys, some sharing batches). The minimum `J` was
  +0.01002 in the 11,920 complete rows. In the other 5,257 rows the
  minimum analytical lower bound was +0.00866. Even before KL and drift,
  no observed reduction covered the compute and gate charges. The
  reference screens, including downstream accuracy on copied blocks,
  also retained no positive gate.
- **Fixed gate (R1b).** Copying the final GPT-2 Large block at `gamma = 0.1`
  changed the loss by −0.284% on pool C (descriptive one-sided paired
  test, p = 0.0003). Breaking even under `J` would have required a
  reduction 4.8 times as large. A separate sensitivity check removed the
  memory and parameter charges for all 1,325 extended `copy_next` rows,
  holding the FLOP proxy and latency fixed. No copy won at this hypothetical
  price. The [R1b plan](ot_depth_runs/review/r1b/PLAN.md) correctly fixes
  the test at 0.1. Its rationale overlooks that mean loss also decreased
  through 0.2 on A, D and E. Appendix D.4 distinguishes this observation
  from the fixed evaluation on C.
- **Ten model–pool comparisons (R10–R14).** On the feasible positive gates
  of the standard grid, the lowest selection loss came from the copy on GPT-2 Large and Llama-3.2-1B, the exact midpoint
  on Pythia-410m and the entropic iteration on the other Pythia sizes.
  R14 evaluated 44 selected cells (41 distinct confirmation settings)
  on the confirmation pools. This included reuse of C after R1b.
  All 44 confirmation scores were positive at the specified price.
  For Pythia-410m on A, the entropic selection mean and descriptive
  95% interval use the same 25 batches from R3 at step 143000
  (mean −1.588 and interval [−2.307, −0.863], in units of 10⁻³ nats).
  Of 78 planned paired contrasts (77 distinct difference vectors), 23 had
  both an absolute mean difference of at least 0.001 nats and a pointwise
  95% interval excluding zero. With percentile tails of 0.025/78 in a
  post hoc check, 20 met both criteria. For exact versus entropic the
  counts were 5/10 and 3/10. Grouping the 40 batches in consecutive
  fours preserved these counts. With either choice of tails, 19 of the
  78 intervals lay wholly outside [−0.001, 0.001] nats. Joint resampling
  of the numerator and base loss left the classification relative to
  zero unchanged for all 44 cell intervals. See the
  [cell results](ot_depth_runs/results/ten_screens.md).
- **Llama-3.2-1B (R8).** The five single-block constructions included two
  OT-DUS ablations evaluated before training with output zeroing disabled.
  The variants share five plans. The gate and up plans are recomputed
  after normalising the output map, qualifying the wording of R8 §4.
  The largest observed loss reductions were approximately 0.0061% on
  FineWeb-Edu and 0.011% on Pile validation text (H). H was exploratory
  selection data. On H′ in the later R14 evaluation, none of the paired
  contrasts met both criteria.
- **R8 uncertainty.** Each pool had 750 fixed points (five constructions,
  15 positions and ten positive gates). The 90 additional adaptive points
  on FineWeb-Edu entered selection but lay outside the simultaneous bounds.
  Resampling batches as independent units on each pool separately gave
  approximate one-sided simultaneous 95% lower bounds on ΔL. The minimum
  was −4.46 × 10⁻⁴ nats on FineWeb-Edu and above −0.027% of observed base
  loss on H. See the [calculation](ot_depth_runs/review/stats/multiplicity.py)
  and [output](ot_depth_runs/review/stats/outputs/multiplicity.txt).
  With 12 adjacent pairs and a singleton first or last on FineWeb-Edu,
  one or two bounds respectively fell below −0.001 nats. Estimates can be
  unstable with so few groups. At each of the 840 FineWeb-Edu points,
  every equally weighted subset of at least three distinct observed batches
  had mean ΔL above −0.001 nats. The minimum subset size was two for
  the 750 fixed FineWeb-Edu points and six for the 750 fixed points on H.
  These thresholds concern only the recorded samples and grids.
- **Trajectory (Pythia-410m).** Position selection by ΔL at `gamma = 1`
  as planned (R3) gave Kendall's tau = −0.500 and `q_perm = 0.978`.
  The first execution (T) selected at `gamma = 0.1` and gave tau = −0.667
  and `q_perm = 0.997`. These are descriptive inclusive upper tails under
  uniform permutations. The nine checkpoints share a training trajectory
  and evaluation batches, so exchangeability is unverified. The original
  plan script omits ties (0.962 and 0.994). The inclusive calculation is
  in `ot_depth_runs/figures/make_figures.py`.
- **Construction diagnostics (R9, item 1).** The finite entropic iteration
  starts from the index-wise average of unit descriptors. In six cells
  across four models, its final unregularised objective exceeded the
  initial value and was 33–48% above the minimum. Renumbering units
  changed its output. The tested variants all gave `J > 0` at positive
  gates. On SwiGLU, both transport methods normalise the up projection
  with compensating down rescaling. The `naive` baseline averages raw
  weights, so the comparison also reflects normalisation.
- **Convergence (R9, item 2).** Some OT-DUS plans had numerical failures
  at positions 0, 5, 6 and 14. Recomputing plans at these four positions
  in double precision in the log domain gave convergence. Loss was
  re-evaluated only at position 6 on the FineWeb-Edu selection pool.
  Both variants again selected gate zero. The results on H and H′ for the
  aligned variant at position 6 use the original solver output.
- **Exploratory checks (R9, items 3 and 4).** Measuring KL and drift on
  every batch instead of the first left `J > 0` at every tested positive
  gate. The break-even multipliers of the efficiency weight moved from
  0.10 to 0.24 on D and from 0.14 to 0.10 on C. The evaluated Pile tokens
  came from 51–259 documents per sample. About half of H came from one
  Gutenberg book and 41% of D from PubMed Central.

The [post hoc checks](ot_depth_runs/review/stats/sensitivity_checks.py)
and [recorded output](ot_depth_runs/review/stats/outputs/sensitivity_checks.txt)
cover the R8 resampling and subset analyses, R14 contrasts, cost sensitivity
and pooled MMLU accuracy. The [statistics guide](ot_depth_runs/review/stats/README.md)
also describes the fixed-copy power calculations.

The [appendix checks](ot_depth_runs/review/stats/README.md#appendix-checks)
verify document crossings in C.2, grouped analyses and matched comparisons,
the six correlations in D.8, the transport diagnostics in Table 8 and
the selection results in Table 13. They run offline on stored measurements.
The original plans, measurement files and selection decisions are unchanged.

## Layout

- `otbli/` -- the reference implementation: unit atomization, a finite
  entropic iteration, gated insertion, the two-stage protocol, the
  accuracy-domain variant (`otbli/otbli/task_protocol.py`) and the gate
  constants (`otbli/otbli/config.py`). Results of the reference screens and
  confirmations: `otbli/results/`. Its comments number sections and equations
  as in the original specification of the method (see *Numbering in code
  comments* below).
- `ot_depth_runs/` -- the extended pipeline (`otdepth.py`, `run_screen.py`,
  `run_final_pool.py`): experiments E1-E7, the positive control, the
  trajectory test, the re-runs (`review/`) and R8-R14.
- `ot_depth_runs/results/` -- `C_eff` and `J` (or a lower bound when
  terms are missing) computed from the stored records. The records of the
  runs are kept as the jobs wrote them. Some hold a
  `Ceff` of their own, whose latency term measures only timing noise and not the
  latency of the block; no analysis uses it.
- `pythia_code/` -- a third, separately written implementation for Pythia,
  used to cross-check the other two.

### Names used in the paper

- *Extended pipeline*: `ot_depth_runs/`, which ran every screen of the
  paper's Sections 4.1-4.6. *Reference pipeline*: `otbli/`, which ran the
  experiments of Section 4.7. The paper mentions the third implementation,
  `pythia_code/`, only in Appendix D.9, for the runs that preceded the plan of
  the trajectory test.
- *Small-gate screens*: E2, E3, E4, E5, E7 and T, the first execution of the
  trajectory test; gates up to 0.1. Some files call them first screens.
- *Full-grid screens*: the 56 screens of R1, R2, R3, R4 and R4b, with gates
  up to 1. The files of November 2026 call them re-runs.
- *The ten screens*: the six models on their selection pools, GPT-2 Large on
  pools D, E and H, and Llama-3.2-1B on H, with every construction at every
  position. R10-R13 complete them and R14 evaluates the cells picked by loss.
- *Transport constructions*. `hard_ot` uses an optimal assignment to form
  an exact midpoint. With ties, different optimal assignments may give
  different midpoint measures. `barycenter` uses the finite entropic
  iteration. The raw average is `naive` and the next-block copy is
  `copy_next`.
- *Experiments with the reference pipeline*: the two-stage screen of GPT-2
  Large, TinyLlama-1.1B and Mistral-7B, the constructions and loss-only
  candidates at (F12,F13), and downstream accuracy (E6a and E6b, E6 in the
  paper). Some files call them initial experiments.

## Where each result lives

The first column gives the short name of each run. Screen results are in
`ot_depth_runs/results/<name>/`. R1b and R14 results are in
`ot_depth_runs/results/confirmation.csv`.

| In the paper | What | Where |
|---|---|---|
| All screens | `C_eff`, `J` or its lower bound, feasibility where recorded and verdicts, the ten-screen comparison and the cells evaluated on confirmation pools | `ot_depth_runs/results/` (README, `make_results.py`, `ceff.csv`, `summary.csv`, `ten_screens.md`) |
| Reference pipeline: two-stage screen | GPT-2 Large, TinyLlama, Mistral-7B; matching diagnostic | `otbli/results/full_scale_*.json`, `otbli/results/*_allpos_corrected/`, `otbli/results/*_confirmation_*/` |
| Reference pipeline: constructions at (F12,F13) | six constructions, one separate-pool evaluation each (loss-only candidates) | `otbli/results/gpt2_baseline_comparison/`, `otbli/results/gpt2_confirmation_f12_f13_g03/` |
| Cross-check | reference vs. extended pipeline | `otbli/results/crosscheck/`, `ot_depth_runs/runs/calibration_gpt2_v2/` |
| E1 | four constructions at (F12,F13) | `ot_depth_runs/build_locked_gpt2.py`; output captured in R5 |
| E2 | Pythia 410m-2.8b, every position | `ot_depth_runs/runs/e2_pythia-*/` |
| E3 | `copy_next`, `hard_ot`, GPT-2 Large | `ot_depth_runs/runs/e3_copy_next/`, `ot_depth_runs/runs/e3_hard_ot/` |
| E4 | Pythia-1.4b, nine checkpoints | `ot_depth_runs/runs/e4_step*/` |
| E5 | GPT-2 Large on pools A, D, E; correction for the maximum (max-t) | `ot_depth_runs/runs/e5_pool*/`; `ot_depth_runs/review/stats/multiplicity.py`, `ot_depth_runs/runs/e5_maxt/` (computed again in December 2026 with 10,000,000 resamples) |
| E6a, E6b (reference pipeline) | downstream accuracy | `otbli/results/task_gate_pythia-*.json`, `otbli/results/results_standard_suite/` |
| E7 | OpenWebText, WikiText-103 | `ot_depth_runs/runs/e7_openwebtext/`, `ot_depth_runs/runs/e7_wikitext/` |
| Positive control | detection threshold of the selection code: with the values of the extended pipeline (in the paper) and, first, with those of the reference pipeline | `ot_depth_runs/positive_control_extended.py`, `ot_depth_runs/positive_control_extended_output.txt`; `ot_depth_runs/positive_control.py`, `ot_depth_runs/positive_control_output.txt` |
| T (trajectory test) | plan, script, first execution | `ot_depth_runs/preregistration_trajectory.md`, `ot_depth_runs/preregistration_timestamp.txt`, `ot_depth_runs/prereg_trajectory_test.py`, `ot_depth_runs/runs/prereg410m_*` |
| R1 | `copy_next` at position 34, full grid, pools A, D, E | `ot_depth_runs/review/r1/` (with `run_screen.py` as R1 ran it) |
| R2 | three best positions of each of 27 screens; latency | `ot_depth_runs/review/r2/` (outputs in `r2_results.tgz`) |
| R3, R4, R5 | trajectory test as written; held-out pool H; E1 re-run | `ot_depth_runs/review/r345/` (outputs in `r345_results.tgz`) |
| R4b, R1b | pool D and H screens; out-of-sample confirmation | `ot_depth_runs/review/r4b_r1b/` (outputs in `r4b_r1b_results.tgz`), `ot_depth_runs/review/r1b/PLAN.md` |
| R6, R7 | job timeline; pool overlap | `ot_depth_runs/review/r6_r7/` |
| R8 | Llama-3.2-1B and the OT-DUS alignment | `ot_depth_runs/review/r8/` (plan, results, analysis), `ot_depth_runs/runs/r8/`, `ot_depth_runs/r8_*.py`, `ot_depth_runs/run_screen_r8.py`, `ot_depth_runs/test_r8.py`, `ot_depth_runs/third_party/OpT-DeUS/` |
| R9 | checks requested by an external review (exploratory); item 1: order dependence of the barycenter as run; item 2: converged plans at four positions and loss at position 6 on FineWeb-Edu; item 3: KL and drift on every batch; item 4: composition of the evaluated tokens | `ot_depth_runs/review/r9/` (plan, run record, results, analysis), `ot_depth_runs/runs/r9/`, `ot_depth_runs/r9_*.py`, `ot_depth_runs/r9_*.sbatch`, `ot_depth_runs/r9_*.sh`, `ot_depth_runs/test_r9.py` |
| R10, R11, R12, R13 | the grid points that complete the ten screens: `hard_ot` and `barycenter` (R10, R11), `naive` and `copy_next` (R12 for GPT-2 Large, R13 for Pythia) | `ot_depth_runs/review/r10/` to `ot_depth_runs/review/r13/` (plans; README in `r10/`; outputs in `r10_results.tgz` to `r13_results.tgz`), `ot_depth_runs/run_screen_r10.py`, `ot_depth_runs/r10_constructions.py`, `ot_depth_runs/test_r10.py`, job lists and scripts `ot_depth_runs/r10*` to `ot_depth_runs/r13*` |
| R14 | the best cell of every construction on the ten screens, evaluated once on a confirmation pool | `ot_depth_runs/review/r14/` (plan; outputs in `r14_results.tgz`), `ot_depth_runs/oos_r14.py`, `ot_depth_runs/r14_cells.json`, job list and scripts `ot_depth_runs/r14*` |
| Computational cost of one block | the latency of one block against the model without it, for `C_eff`: GPT-2 Large, Pythia-410m, Pythia-1.4b (R2); Pythia-1b, Pythia-2.8b, Llama-3.2-1B (December 2026) | `ot_depth_runs/results/ceff.csv`; `ot_depth_runs/review/r2/`; `ot_depth_runs/review/latency_extra/`, `ot_depth_runs/runs/latency_extra/`, `ot_depth_runs/measure_latency.py` |
| Figures | 1, 2 and 4-6: shortfall, decomposition of `J`, gamma profiles, position profiles, trajectory; 3: price of compute; 7: R8 | `ot_depth_runs/figures/make_figures.py`; `ot_depth_runs/figures/make_price_figure.py`; `ot_depth_runs/figures/make_r8_figure.py` |
| CPU-only checks | power for a fixed feasible copy, R8 grouping and R14 multiplicity checks, price sensitivity, cross-pool transfer, paired contrasts; grid points above the price of the block plus the charge on the gate; the terms of `J` in the two pipelines; sensitivity to the other constants of `J`; the prices implied by scaling laws and other numbers of the paper; the counts of intervals below or above zero, without resampling; the corrections for multiplicity and the simultaneous bounds | `ot_depth_runs/review/stats/` (`power_exact_e6a.py`, `power_sensitivity.py`, `sensitivity_checks.py`, `price_sensitivity.py`, `count_points.py`, `terms_of_J.py`, `constants_sensitivity.py`, `paper_numbers.py`, `interval_counts.py`, `multiplicity.py`; outputs in `outputs/`) |

## Numbering in code comments

The code of `otbli/` and `pythia_code/` (docstrings and comments), their logs,
`otbli/ARCHITECTURES.md` and the plan of the trajectory test were written before
the paper. They number sections, equations, propositions and tables as in the
original specification of the method, a draft that is not part of this
repository; where they say "the paper", they mean that specification.
`pythia_code/` follows an earlier version of it, whose equation numbers differ
by one in places. `ot_depth_runs/` uses the same equation numbers for the
objective and the rules, and `ot_depth_runs/review/r8/PLAN.md` the same
Section 3.6; the other section and table numbers in `ot_depth_runs/` refer to
earlier drafts of this paper (the plans and reports under `review/`) or to the
plan documents themselves. The R8 and R9 plans on `main` are edited reading
copies. The input manifests identify the original plans at `542a1ca`. The
table maps the specification's numbers to the paper.

| Topic | `otbli/`, `ot_depth_runs/` | `pythia_code/` | Paper |
|---|---|---|---|
| The method as a whole | Section 3 | - | Section 3 |
| Gate; exact fallback; base weights untouched | eq. (3.24); Section 6.1, note (ii) | eq. 3.23 | Section 3.1, eq. (1) |
| Barycenter, ground cost, solver | Sections 3.1-3.2; eqs. (3.12), (3.15)-(3.18); Section 6.1, note (i) | Sections 3.1-3.2; eqs. 3.14, 3.16-3.17 | Section 3.2, eq. (2); Appendix B.1 ("Computation of the barycenter") |
| Coupled unit descriptors; invariance to the order of the units | Propositions 3.1-3.2 | Prop. 3.1 | Appendix B.1 ("Invariance to the order of the units") |
| Design principle (orbits of the symmetry group); drift identity | Section 3.6; Section 6.1, note (iii) | Section 3.6 | Section 3.2; the drift: Section 3.3 ("Measurements and objective"), Appendix C.1 ("Drift") |
| SwiGLU rescaling gauge | Section 3.6, remark (i) | - | Appendix B.1 ("Gauge fixing for SwiGLU") |
| Baseline constructions | Section 4 | - | Section 3.2 ("Baselines"); Appendix B.1 ("The other constructions") |
| Cost of the block, `C_eff` | eq. (3.34) | eqs. 3.33-3.35 | Section 3.1; Appendix B.2; as computed by `otbli/`: Appendix F.1 |
| Gate selection: grid, measurements, feasibility, objective, tie-break, refinement | Section 3.4; eqs. (3.29)-(3.44) | Section 3.4; eqs. 3.28-3.43 | Sections 3.1 and 3.3, eq. (3); Appendices B.3 and C.1 |
| Materiality, retention, confirmation; the single confirmation; the loss-only secondary rule | eqs. (3.47), (3.48); Section 6.3 | eqs. 3.45, 3.47, 3.48 | Section 3.3 ("Materiality and confirmation"); Appendix C.2 ("Confirmation verdict"); the loss-only rule: Appendix F.2 ("By the loss alone") |
| Constants; two-stage screening | Section 6.1 | Sections 5 and 6 | Section 3.3 and Appendix B.3 ("Constants"); the two stages: Appendix F.1; the accuracy form of the rule: Appendix F.3 ("The rule in accuracy form") |
| Mechanism diagnostics: exact recovery, drift check, matching | Section 6.4; eq. (3.49); Corollary 3.1 | Section 3.6 (diagnostic) | Section 3.1 ("Exact fallback"); the drift: Appendices C.1 ("Drift") and F.1; matching: Appendix D.6 ("There is little correspondence to recover") |
| Generation with an active gate (not supported) | Section 6.1, note (ii) | - | Section 5 ("No inserted block pays for itself"); Appendix F.3 ("Setup") |
| Full-scale evaluation and its tables; trajectory follow-up | Sections 5-6; Tables 2 and 5-7; Section 6.5 | Section 6; Section 6.5 | Section 4.7 and Appendix F.2; Appendix D.9 |

The numbering above follows the 28 December 2026 draft (appendices A–H).
The revised paper reports R8 in Table 2 and the GPT-2 Large max-t results
in Table 6. See the [table mapping](ot_depth_runs/results/README.md#reading-the-revised-tables)
for the revised R14 comparisons. The specification's full-scale evaluation
corresponds to the reference pipeline.

## History

The work was recorded in three stages, and the commits cited in the paper
keep their hashes:

- `b7d6ccf` (2 September 2026): E1-E7, the positive control, the first
  execution of the trajectory test and the three implementations. Every
  screen of the extended pipeline reported in the paper was run with the
  rule that minimises `J`. The rule has also required `dL <= 0` since
  2 September.
- November 2026: the re-runs (R1-R7, R1b, R4b), the figure scripts, the R2
  outputs and the CPU-only checks. The R1b plan was committed in `7d37f8c`,
  after the screens of R1, from which it takes the candidate and the gate, and
  before any evaluation of a candidate on pool C.
- December 2026: R8. `3869e96` commits the plan and the code before any
  run, `e20568c` the pinned model revision and pool hashes, and `8d4c953`
  the results and analysis. The branches that some older files name,
  `reruns-2026-11` and `r8-llama`, ended at tag `v2.1` and are part of `main`.
- After tag `v2.1`: R9, exploratory checks requested by an external review
  of the manuscript (December 2026). `c3cd54b` commits the plan and the
  code. They were written before any R9 computation, and every job verified
  their hashes, but that commit was made after the first run. The commit
  after it adds the results and the analysis of item 1, the next those of
  items 3 and 4. The results of item 2, which ran on 15 December 2026, were
  added after tag `v2.3`.
- Tag `v2.2` (15 December 2026): the changes to the paper after an external
  review of 14 December 2026, with the inclusive upper permutation tail for Kendall’s tau
  in the figure script and a script that recomputes numbers of the paper from the
  files of this repository (now `ot_depth_runs/review/stats/paper_numbers.py`).
  R1-R14 used `otdepth.py` as it stands at this tag.
- 18 December 2026 (`542a1ca`, not tagged): the scripts and outputs behind the
  paper's account of the terms of `J` and of the price of the block, the
  positive control with the values of the extended pipeline, and the latency
  job, committed before it was run.
- Tag `v2.3` (December 2026): the latency of one block measured for all six
  models of the extended pipeline, the results of R10-R14, and
  `ot_depth_runs/results/`. The analyses, the figures and `otdepth.py` use the
  `C_eff` that includes this latency. Files replaced by newer ones were
  removed; they are in tag `v2.2`.
- After tag `v2.3`: the plans, the code and the job scripts of R10-R14, which
  had been kept outside the repository. By our records the plans were written
  before the runs, that of R14 before R12 and R13 had finished, but they were
  committed after them. Each job recorded the SHA-256 of its plan and code, and
  the files committed here have those hashes (`ot_depth_runs/review/r10/README.md`).
  New tests of this code on small models (`ot_depth_runs/test_r10.py`), written
  after the runs. The results of item 2 of R9. Numerical power for a fixed
  candidate in the downstream-accuracy test (`ot_depth_runs/review/stats/README.md`, Section 2);
  the counts of intervals without resampling and the corrections for multiplicity
  with 10,000,000 resamples (Section 9 there).
  Working notes and files that no result of the paper depends on were removed;
  they are in tag `v2.3`.

All commit times are self-recorded; none of the plans was registered
externally.

## Data and provenance

Every model and corpus was obtained from the Hugging Face Hub; the paper's
appendix lists identifiers, versions and licences. The commits in the
Hugging Face cache of the cluster, which all runs used, are in
`ot_depth_runs/review/versions/hf_cache_versions.txt` (18 December 2026;
the user's directories are left out of the paths). Pool construction is
documented in [PROVENANCE.md](ot_depth_runs/PROVENANCE.md).

- Sections 1 and 2 of that file describe the original and padded versions
  of A and B. Use the pool hash recorded by each run to identify the version.
- [pools/manifest.json](ot_depth_runs/pools/manifest.json) records `C_final`,
  `D_sel`, `E_sel` and `G_pile`. Its history also records `F_openwebtext`.
  Section 5 of PROVENANCE.md documents the separate `G_wikitext` build.
- The [R3–R5 archive](ot_depth_runs/review/r345/r345_results.tgz) contains
  `pools_heldout/manifest.json` for H and H′, built by
  `ot_depth_runs/make_heldout_pools.sh`.
- [pools_r8/manifest.json](ot_depth_runs/pools_r8/manifest.json) records
  the two FineWeb-Edu pools used in R8.

The repository omits tokenized pools, weight caches and locked candidate
weights (`*.pt`). Use the corresponding build scripts, source revisions
and run settings when regenerating these files.

## Reproducing

The model evaluations used SCITAS Kuma (EPFL), one H100 per job, with
float32 model weights. R9 also used double precision for solver checks.

- Environments: `otbli/requirements.txt` and `ot_depth_runs/requirements.txt`
  for the original runs. The re-runs and R8-R14 used PyTorch 2.14.1 and
  Transformers 4.57.6 (`ot_depth_runs/review/r1/r1_env_versions.txt`), and
  R8-R14 also POT 0.9.5.
- SLURM scripts: `otbli/slurm/`, `ot_depth_runs/*.sbatch`.
- Step by step: `ot_depth_runs/RUNBOOK.md` (E1-E7), the READMEs under
  `ot_depth_runs/review/` (re-runs), `ot_depth_runs/review/r8/RUNBOOK.md` (R8),
  `ot_depth_runs/review/r9/RUNBOOK.md` (R9), `ot_depth_runs/review/r10/README.md`
  (R10-R14).
- For an offline R8 analysis of stored runs, use [R8 §6](ot_depth_runs/review/r8/RUNBOOK.md#6-analysis-cpu)
  on `main`. The historical analysis predates the latency correction.
- For R8 or R9 model runs, follow the **current** [R8](ot_depth_runs/review/r8/RUNBOOK.md)
  or [R9](ot_depth_runs/review/r9/RUNBOOK.md) instructions in a fresh copy
  for each run. Start in Bash at the repository root on shared storage.
  Set `run=r9` instead for R9, which requires the original R8 records.
  The export leaves out the selected run's outputs and job manifest.
  The original manifest is saved separately for verification. Set up
  `~/otbli` first as in `ot_depth_runs/RUNBOOK.md` §2.

      set -eo pipefail
      run=r8
      project=$PWD
      rev=542a1ca92426baacaa74092b94324a432668d95c
      work=$(mktemp -d "$project/../ot-$run.XXXXXXXX")
      git archive "$rev" ot_depth_runs otbli | tar -C "$work" \
          --exclude="ot_depth_runs/runs/$run" --exclude="ot_depth_runs/logs" \
          --exclude="ot_depth_runs/review/$run/INPUTS.sha256" \
          --exclude=ot_depth_runs/review/r8/preflight.json \
          --exclude=ot_depth_runs/review/r8/results -xf -
      git show "$rev:ot_depth_runs/review/$run/INPUTS.sha256" > "$work/original.sha256"
      cd "$work/ot_depth_runs"
      mkdir -p logs
      cmp "$HOME/otbli/otbli/config.py" ../otbli/otbli/config.py

  Preserve the tracked manifests and run files in the original repository.
  Downloading missing models and corpora requires network access.
- Revision `542a1ca` holds the code of tag `v2.2` and the latency job. The jobs of R8-R14 and of the
  latency run compare their inputs with the lists
  `ot_depth_runs/review/*/INPUTS.sha256`, which refer to that code. The files of
  R10-R14 themselves were committed later: for these runs stay on `main` and
  restore the one shared file that has changed since, with
  `git checkout v2.2 -- ot_depth_runs/otdepth.py`.
- `C_eff` and `J` or its lower bound for every screen: `python3 -I results/make_results.py --check`
  from `ot_depth_runs/` (NumPy only, under a minute).
- The outputs of the re-runs and of R10-R14 are stored as archives.
  `ot_depth_runs/review/stats/README.md` shows how to unpack them and rerun
  the analyses; `ot_depth_runs/review/r8/analysis/README.md` does the same
  for R8 and `ot_depth_runs/review/r9/analysis/README.md` for R9.

## Licence

MIT (see `LICENSE`), except `ot_depth_runs/third_party/OpT-DeUS/`, which
reproduces functions of the code released with OT-DUS (Cao, Wang and
Aletras) under the Apache License 2.0; see the `LICENSE` and `NOTICE.md` in
that directory.

The texts in `ot_depth_runs/pools/` are not covered by these licences.
`pool_A.jsonl` and `pool_B.jsonl` come from `monology/pile-uncopyrighted`, whose
components keep the terms of their sources; `G_wikitext.jsonl` comes from
WikiText-103 (CC BY-SA 3.0, GFDL).

## Status

Manuscript in preparation by Nikitas Georgakis, EPFL.
