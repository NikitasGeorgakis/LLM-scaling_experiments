# OT-BLI: training-free layer insertion with an exact safe fallback

Code, SLURM scripts, logs, results and provenance for the paper
*Training-Free Depth Up-Scaling with an Exact Safe Fallback:
Optimal-Transport Barycentric Layer Insertion*
(N. Georgakis, EPFL; manuscript in preparation).

The paper asks whether a pretrained language model can be made deeper,
without any training, by inserting a new block between two adjacent frozen
ones. The block enters through a residual gate
`G_{m,gamma}(h) = (1 - gamma) h + gamma G_m(h)`, whose `gamma = 0` endpoint
recovers the base model bit-exactly. The gate value is chosen by a
pre-specified objective `J` that charges the inserted block for its compute
(constants: `GateConfig` in `otbli/otbli/config.py`), with a materiality
margin of 1e-3 nats, and is confirmed once on a disjoint pool.

## Results in brief

- **No gate is retained.** Under `J` the selected gate is `gamma* = 0` in
  every screen: GPT-2 Large, TinyLlama-1.1B, Mistral-7B, Pythia 410m to 2.8b
  (also over nine training checkpoints) and Llama-3.2-1B; every insertion
  position (for TinyLlama-1.1B and Mistral-7B, the two positions that the
  two-stage screen ranks first); five constructions and a random control;
  Pile training and validation text, OpenWebText, WikiText-103 and
  post-cutoff web text; downstream accuracy; also when the gate is screened
  up to `gamma = 1`.
- **The effects behind the null are real but small.** Without the cost term,
  small loss reductions are detectable and replicate across pools. The
  largest, a copy of the last block of GPT-2 Large, is confirmed at a
  pre-specified gate on an untouched pool (R1b: -0.28 % of the loss,
  one-sided p = 3e-4) and still falls 4.8x short of paying for the block. At
  none of the 17,177 grid points of the extended pipeline does the loss fall
  by more than the price of the block, `0.5 C_eff + 0.01 gamma^2` of `L0`.
- **Every construction on ten screens (R10-R14, December 2026).** In sample
  the copy of the next block lowers the loss most on the GPT-2 Large and
  Llama-3.2-1B screens, and the barycenter on the Pythia screens. Evaluated
  once on fresh text, the best cells of the constructions still lower the
  loss for GPT-2 Large (the copy most, by 0.35-0.73 %), raise it for Pythia,
  and change it by less than 0.008 % for Llama-3.2-1B. None of the 44 cells
  would be retained (`ot_depth_runs/results/ten_screens.md`).
- **R8, specified before it was run.** On Llama-3.2-1B, none of five
  constructions, including the released OT-DUS alignment of Cao, Wang and
  Aletras, retains a gate or lowers the loss by more than 0.006 % on text
  crawled after the model's knowledge cutoff (0.011 % on Pile validation
  text). These are point estimates; the simultaneous 95 % bounds over all
  cells exclude reductions above 0.022 % (0.027 %).
- **Trajectory test** (time-stamped analysis plan, Pythia-410m): as written
  (R3), Kendall's tau = -0.50, exact one-sided p = 0.98; the hypothesis is
  not supported. The first execution, which selected positions at
  `gamma = 0.1` instead of `gamma = 1`, gave tau = -0.667, p = 0.997. (The
  script of the plan prints 0.96 and 0.994, which leave out the probability
  of the observed tau; the exact values are those of
  `ot_depth_runs/figures/make_figures.py`.)
- **R9, item 1 (exploratory, December 2026).** The "barycenter" of the
  screens is an entropic iteration started from the index-wise average of
  the two layers. At six cells in four models its value of the barycenter
  objective is 33-48 % above the minimum, and its output depends on how the
  units are numbered. No verdict depends on this: renumbered,
  order-independent and exact versions all give `J > 0` and loss reductions
  of the same order, and the exact barycenter (`hard_ot`) is no better
  (`ot_depth_runs/review/r9/README.md`).
- **R9, items 3 and 4 (exploratory, December 2026).** KL and drift measured
  on every batch instead of the first change no verdict (`J > 0` at every
  gate), but the break-even multipliers of the efficiency weight move (pool D
  0.10 to 0.24, out of sample 0.14 to 0.10). The tokens that a screen
  evaluates on a Pile pool come from 51-259 documents, a few of which
  dominate: pool H is about half one Gutenberg book, pool D 41 % PubMed
  Central.

## Layout

- `otbli/` -- the reference implementation: unit atomization, entropic
  free-support barycenter, gated insertion, the two-stage protocol, the
  accuracy-domain variant (`otbli/otbli/task_protocol.py`) and the gate
  constants (`otbli/otbli/config.py`). Results of the reference screens and
  confirmations: `otbli/results/`. Its comments number sections and equations
  as in the original specification of the method (see *Numbering in code
  comments* below).
- `ot_depth_runs/` -- the extended pipeline (`otdepth.py`, `run_screen.py`,
  `run_final_pool.py`): experiments E1-E7, the positive control, the
  trajectory test, the re-runs (`review/`) and R8-R14.
- `ot_depth_runs/results/` -- `C_eff` and `J` of every grid point of every
  screen, computed from the stored records; every analysis reads `C_eff` from
  here. The records of the runs are kept as the jobs wrote them, and their
  own `Ceff` and `J` fields leave out the latency of the block.
- `pythia_code/` -- a third, separately written implementation for Pythia,
  used to cross-check the other two.

### Names used in the paper

- *Extended pipeline*: `ot_depth_runs/`, which runs every screen of the
  paper's main experiments. *Reference pipeline*: `otbli/`, which runs the
  initial experiments. *Third implementation*: `pythia_code/`.
- *First screens*: E2, E3, E4, E5, E7 and T, the first execution of the
  trajectory test; gates up to 0.1.
- *Full-grid screens*: the 56 screens of R1, R2, R3, R4 and R4b, with gates
  up to 1. The files of November 2026 call them re-runs.
- *The ten screens*: the six models on their selection pools, GPT-2 Large on
  pools D, E and H, and Llama-3.2-1B on H, with every construction at every
  position. R10-R13 complete them and R14 evaluates their best cells.
- *Matched constructions*: `hard_ot` (the barycenter computed exactly) and
  `barycenter` (computed by the entropic iteration). *Unmatched average*:
  `naive`. *Copy*: `copy_next`.
- *Initial experiments*: the two-stage screen of GPT-2 Large, TinyLlama-1.1B
  and Mistral-7B, the constructions and loss-only candidates at (F12,F13),
  and E6a and E6b, all run with the reference pipeline.

## Where each result lives

The first column gives the short names of the paper's tables. The numbers of
each screen are in `ot_depth_runs/results/<name>/`, those of R1b and R14 in
`ot_depth_runs/results/confirmation.csv`; the paths below hold the records and
the code.

| In the paper | What | Where |
|---|---|---|
| All screens | `C_eff`, `J`, feasibility and verdict of every grid point; the ten-screen comparison (the paper's Tables 1, 2 and 9); the cells evaluated on confirmation pools | `ot_depth_runs/results/` (README, `make_results.py`, `ceff.csv`, `summary.csv`, `ten_screens.md`) |
| Initial experiments: two-stage screen | GPT-2 Large, TinyLlama, Mistral-7B; matching diagnostic | `otbli/results/full_scale_*.json`, `otbli/results/*_allpos_corrected/`, `otbli/results/*_confirmation_*/` |
| Initial experiments: constructions at (F12,F13) | six constructions, one disjoint-pool evaluation each (loss-only candidates) | `otbli/results/gpt2_baseline_comparison/`, `otbli/results/gpt2_confirmation_f12_f13_g03/` |
| Cross-check | reference vs. extended pipeline | `otbli/results/crosscheck/`, `ot_depth_runs/runs/calibration_gpt2_v2/` |
| E1 | four constructions at (F12,F13) | `ot_depth_runs/build_locked_gpt2.py`; output captured in R5 |
| E2 | Pythia 410m-2.8b, every position | `ot_depth_runs/runs/e2_pythia-*/` |
| E3 | `copy_next`, `hard_ot`, GPT-2 Large | `ot_depth_runs/runs/e3_copy_next/`, `ot_depth_runs/runs/e3_hard_ot/` |
| E4 | Pythia-1.4b, nine checkpoints | `ot_depth_runs/runs/e4_step*/` |
| E5 | GPT-2 Large on pools A, D, E; max-t | `ot_depth_runs/runs/e5_pool*/`, `ot_depth_runs/runs/e5_maxt/` |
| E6a, E6b (initial experiments) | downstream accuracy | `otbli/results/task_gate_pythia-*.json`, `otbli/results/results_standard_suite/` |
| E7 | OpenWebText, WikiText-103 | `ot_depth_runs/runs/e7_openwebtext/`, `ot_depth_runs/runs/e7_wikitext/` |
| Positive control | detection threshold of the selection code: with the values of the extended pipeline (in the paper) and, first, with those of the reference pipeline | `ot_depth_runs/positive_control_extended.py`, `ot_depth_runs/positive_control_extended_output.txt`; `ot_depth_runs/positive_control.py`, `ot_depth_runs/positive_control_output.txt` |
| T (trajectory test) | plan, script, first execution | `ot_depth_runs/preregistration_trajectory.md`, `ot_depth_runs/preregistration_timestamp.txt`, `ot_depth_runs/prereg_trajectory_test.py`, `ot_depth_runs/runs/prereg410m_*` |
| R1 | `copy_next` at position 34, full grid, pools A, D, E | `ot_depth_runs/review/r1/` |
| R2 | three best positions of each of 27 screens; latency | `ot_depth_runs/review/r2/` (outputs in `r2_results.tgz`) |
| R3, R4, R5 | trajectory test as written; held-out pool H; E1 re-run | `ot_depth_runs/review/r345/` (outputs in `r345_results.tgz`) |
| R4b, R1b | pool D and H screens; out-of-sample confirmation | `ot_depth_runs/review/r4b_r1b/` (outputs in `r4b_r1b_results.tgz`), `ot_depth_runs/review/r1b/PLAN.md` |
| R6, R7 | job timeline; pool overlap | `ot_depth_runs/review/r6_r7/` |
| R8 | Llama-3.2-1B and the OT-DUS alignment | `ot_depth_runs/review/r8/` (plan, results, analysis), `ot_depth_runs/runs/r8/`, `ot_depth_runs/r8_*.py`, `ot_depth_runs/run_screen_r8.py`, `ot_depth_runs/test_r8.py`, `ot_depth_runs/third_party/OpT-DeUS/` |
| R9 | checks requested by an external review (exploratory); item 1: order dependence of the barycenter as run; item 3: KL and drift on every batch; item 4: composition of the evaluated tokens | `ot_depth_runs/review/r9/` (plan, run record, results, analysis), `ot_depth_runs/runs/r9/`, `ot_depth_runs/r9_*.py`, `ot_depth_runs/r9_*.sbatch`, `ot_depth_runs/r9_*.sh`, `ot_depth_runs/test_r9.py` |
| R10, R11, R12, R13 | the grid points that complete the ten screens: `hard_ot` and `barycenter` (R10, R11), `naive` and `copy_next` (R12 for GPT-2 Large, R13 for Pythia) | `ot_depth_runs/review/r10/` to `ot_depth_runs/review/r13/` (README in `r10/`; outputs in `r10_results.tgz` to `r13_results.tgz`) |
| R14 | the best cell of every construction on the ten screens, evaluated once on a confirmation pool | `ot_depth_runs/review/r14/` (outputs in `r14_results.tgz`) |
| Computational cost of one block | the latency of one block against the model without it, for `C_eff`: GPT-2 Large, Pythia-410m, Pythia-1.4b (R2); Pythia-1b, Pythia-2.8b, Llama-3.2-1B (December 2026) | `ot_depth_runs/results/ceff.csv`; `ot_depth_runs/review/r2/`; `ot_depth_runs/review/latency_extra/`, `ot_depth_runs/runs/latency_extra/`, `ot_depth_runs/measure_latency.py` |
| Figures | gamma profiles, J decomposition, shortfall, position profiles, trajectory; price of compute; R8 | `ot_depth_runs/figures/`, `ot_depth_runs/review/stats/`, `ot_depth_runs/review/r8/analysis/` |
| CPU-only checks | power simulation, price sensitivity, cross-pool transfer, paired contrasts; grid points above the price of the block; the terms of `J` in the two pipelines; sensitivity to the other constants of `J` | `ot_depth_runs/review/stats/` (`count_points.py`, `terms_of_J.py`, `constants_sensitivity.py`; outputs in `outputs/`) |

## Numbering in code comments

The code and the older documents in `otbli/` and `pythia_code/` (READMEs,
docstrings, comments, the analysis plan and the logs) were written before the
paper. They number sections, equations, propositions and tables as in the
original specification of the method, a draft that is not part of this
repository; where their comments say "the paper", they mean that
specification. `pythia_code/` follows an earlier version of it, whose
equation numbers differ by one in places. `ot_depth_runs/` uses the same
equation numbers for the objective and the rules, and
`ot_depth_runs/review/r8/PLAN.md` the same Section 3.6; the other section
numbers in `ot_depth_runs/` refer to earlier drafts of this paper (the
reports under `review/`) or to the plan documents themselves.
Time-stamped files are kept as they were. The table maps the specification's
numbers to the paper.

| Topic | `otbli/`, `ot_depth_runs/` | `pythia_code/` | Paper |
|---|---|---|---|
| The method as a whole | Section 3 | - | Section 3 |
| Gate; exact fallback; base weights untouched | eq. (3.24); Section 6.1, note (ii) | eq. 3.23 | Section 3.1, eq. (1) |
| Barycenter, ground cost, solver | Sections 3.1-3.2; eqs. (3.12), (3.15)-(3.18); Section 6.1, note (i) | Sections 3.1-3.2; eqs. 3.14, 3.16-3.17 | Section 3.2, eq. (2); Appendix B.1 ("Computation of the barycenter") |
| Coupled unit descriptors; invariance to the order of the units | Propositions 3.1-3.2 | Prop. 3.1 | Appendix B.1 ("Invariance to the order of the units") |
| Design principle (orbits of the symmetry group); drift identity | Section 3.6; Section 6.1, note (iii) | Section 3.6 | Section 3.2; Appendix B.3, eq. (4) |
| SwiGLU rescaling gauge | Section 3.6, remark (i) | - | Appendix B.1 ("Gauge fixing for SwiGLU") |
| Baseline constructions | Section 4 | - | Section 3.2 ("Baselines"); Appendix B.1 ("The other constructions") |
| Cost of the block, `C_eff` | eq. (3.34) | eqs. 3.33-3.35 | Section 3.1; Appendix B.2 |
| Gate selection: grid, measurements, feasibility, objective, tie-break, refinement | Section 3.4; eqs. (3.29)-(3.44) | Section 3.4; eqs. 3.28-3.43 | Sections 3.1 and 3.3, eq. (3); Appendices B.4 and C.1 |
| Materiality, retention, confirmation; the single confirmation; the loss-only secondary rule | eqs. (3.47), (3.48); Section 6.3 | eqs. 3.45, 3.47, 3.48 | Section 3.3 ("Materiality and confirmation"); Appendix F.3 |
| Constants; two-stage screening | Section 6.1 | Sections 5 and 6 | Appendix B.4 ("Constants fixed in advance"); Appendix F.1 ("Two-stage screening"); the accuracy form of the rule: Appendix F.4 |
| Mechanism diagnostics: exact recovery, drift check, matching | Section 6.4; eq. (3.49); Corollary 3.1 | Section 3.6 (diagnostic) | Section 3.1; Appendix B.3, eq. (4); Appendix F.1 ("The cost in the reference pipeline") and F.2 ("Matching diagnostic") |
| Generation with an active gate (not supported) | Section 6.1, note (ii) | - | Section 6 ("Text and metrics") |
| Full-scale evaluation and its tables; trajectory follow-up | Sections 5-6; Tables 2 and 5-7; Section 6.5 | Section 6; Section 6.5 | Section 4.8 and Appendix F.2; Appendix D.11 |

Section, appendix and equation numbers of the paper are those of the version
of 25 December 2026 (appendices A-H). The specification's full-scale
evaluation is the paper's initial experiments.

## History

The work was recorded in three stages, and the commits cited in the paper
keep their hashes:

- `b7d6ccf` (2 September 2026): E1-E7, the positive control, the first
  execution of the trajectory test and the three implementations. The
  selection rule of the extended pipeline has minimised `J`, instead of the
  loss alone, since the calibration against `otbli/` on 30 August, before any
  screen reported in the paper (`ot_depth_runs/runs/calibration_gpt2_v2/` is
  the calibration after it; the output before it is in tag `v2.2`), and it has
  required `dL <= 0` since 2 September; the paper's Appendix B.5 describes
  both.
- November 2026: the re-runs (R1-R7, R1b, R4b), the figure scripts, the R2
  outputs and the CPU-only checks. The R1b plan was committed in `7d37f8c`,
  before the candidate was built.
- December 2026: R8. `3869e96` commits the plan and the code before any
  run, `e20568c` the pinned model revision and pool hashes, and `8d4c953`
  the results and analysis. The branches that some older files name,
  `reruns-2026-11` and `r8-llama`, ended at tag `v2.1` and are part of `main`.
- After tag `v2.1`: R9, exploratory checks requested by an external review
  of the manuscript (December 2026). `c3cd54b` commits the plan and the
  code. They were written before any R9 computation, and every job verified
  their hashes, but that commit was made after the first run. The commit
  after it adds the results and the analysis of item 1, the next those of
  items 3 and 4. Item 2 has been run; its results are not part of this
  release.
- Tag `v2.2` (15 December 2026): the changes to the paper after an external
  review of 14 December 2026, with the exact one-sided Kendall p-value in the
  figure script and `ot_depth_runs/review/review1214/`, which recomputes
  numbers of the paper from the files of this repository. R1-R14 used
  `otdepth.py` as it stands at this tag.
- 18 December 2026 (`542a1ca`, not tagged): the scripts and outputs behind the
  paper's account of the terms of `J` and of the price of the block, the
  positive control with the values of the extended pipeline, and the latency
  job, committed before it was run.
- Tag `v2.3` (December 2026): the latency of one block measured for all six
  models of the extended pipeline, the results of R10-R14, and
  `ot_depth_runs/results/`. The analyses, the figures and `otdepth.py` use the
  `C_eff` that includes this latency. Files replaced by newer ones were
  removed; they are in tag `v2.2`.

All commit times are self-recorded; none of the plans was registered
externally.

## Data and provenance

Every model and corpus was obtained from the Hugging Face Hub; the paper's
appendix lists identifiers, versions and licences. The commits in the
Hugging Face cache of the cluster, which all runs used, are in
`ot_depth_runs/review/versions/hf_cache_versions.txt` (18 December 2026;
the user's directories are left out of the paths). Pool construction is
documented in `ot_depth_runs/PROVENANCE.md` and in the manifests
`ot_depth_runs/pools/manifest.json` (pools A-G), `pools_heldout/manifest.json`
(pools H and H', built by `ot_depth_runs/make_heldout_pools.sh`; inside
`ot_depth_runs/review/r345/r345_results.tgz`) and
`ot_depth_runs/pools_r8/manifest.json` (R8). Tokenized pools, weight caches
and locked candidate weights (`*.pt`) are not committed; they can be
regenerated from the manifests.

## Reproducing

All runs used SCITAS Kuma (EPFL), one H100 per job, float32.

- Environments: `otbli/requirements.txt` and `ot_depth_runs/requirements.txt`
  for the original runs. The re-runs and R8-R14 used PyTorch 2.14.1 and
  Transformers 4.57.6 (`ot_depth_runs/review/r1/r1_env_versions.txt`), and
  R8-R14 also POT 0.9.5.
- SLURM scripts: `otbli/slurm/`, `ot_depth_runs/*.sbatch`.
- Step by step: `ot_depth_runs/RUNBOOK.md` (E1-E7), the READMEs and reports
  under `ot_depth_runs/review/` (re-runs), `ot_depth_runs/review/r8/PLAN.md`
  and `ot_depth_runs/review/r8/RUNBOOK.md` (R8), `ot_depth_runs/review/r9/PLAN.md`
  and `ot_depth_runs/review/r9/RUNBOOK.md` (R9; the latter in Greek).
- To repeat a run with the code that made it, check out `542a1ca`, which holds
  the code of tag `v2.2` and the latency job. The jobs of R8, R9 and the
  latency run compare their inputs with the lists
  `ot_depth_runs/review/*/INPUTS.sha256`, which refer to that code.
- `C_eff` and `J` of every screen: `python3 -I results/make_results.py --check`
  from `ot_depth_runs/` (NumPy only, under a minute).
- The outputs of the re-runs and of R10-R14 are stored as archives.
  `ot_depth_runs/review/stats/README.md` shows how to unpack them and rerun
  the analyses; `ot_depth_runs/review/r8/analysis/README.md` does the same
  for R8.

## Licence

MIT (see `LICENSE`), except `ot_depth_runs/third_party/OpT-DeUS/`, which
reproduces functions of the code released with OT-DUS (Cao, Wang and
Aletras) under the Apache License 2.0; see the `LICENSE` and `NOTICE.md` in
that directory.

## Status

Manuscript in preparation. Contact: Nikitas Georgakis, EPFL.
