# CPU checks on stored measurements

These CPU analyses use saved model evaluations. The extended pipeline uses
`../../results/ceff.csv` for the cost proxy. The reference accuracy power
model uses the Stage B costs in the task records. The *full-grid screens*
are the 56 screens of R1, R2, R3, R4 and R4b.

## 1. Pool A in the Pythia selection batches (packcheck)

Source: the original E2 log `ot_depth_runs/logs/otd-e2_4154883.out`
(also quoted in `PROVENANCE.md` §2). When E2 was first run on the
200-record pool A, `pack_pool()` stopped with
`pool_A.jsonl: 182967 tokens < 204800`. That count is the GPT-NeoX
tokenisation of records 0–199, EOS separators included.

`pack_pool()` concatenates the records in file order and reshapes the first
204,800 tokens to [25, 8, 1024], so batch b holds tokens [8192·b, 8192·(b+1)).
The padded pool keeps records 0–199 unchanged and appends records 200–349.
Hence, in every Pythia screen on pool A:

| Batches | Source |
|---|---|
| 1–22 | records 0–199 only (22·8192 = 180,224 tokens) |
| 23 | 2,743 tokens from records 0–199, 5,449 from padding |
| 24–25 | padding records only |

Overall, 182,967 / 204,800 = 89.3 % of the selection tokens come from
records 0–199. GPT-2 runs ran on the unpadded pool without error, so all
25 GPT-2 batches come from records 0–199.

Optional direct re-check, on a machine with the Pythia tokenizer:

```python
from transformers import AutoTokenizer
import json
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")
n = 0
for k, line in enumerate(open("ot_depth_runs/pools/pool_A.jsonl")):
    if k == 200:
        break
    n += len(tok(json.loads(line)["text"], add_special_tokens=False).input_ids) + 1
print(n)   # expected 182967
```

## 2. E6a power (`power_exact_e6a.py`, `power_fixed_seed.py`, `power_sim_e6a.py`)

From `ot_depth_runs/review/stats/`, with a temporary output directory, run

```bash
W=$(mktemp -d)
python3 power_exact_e6a.py ../../../otbli/results "$W/power_exact_e6a.json"
python3 power_fixed_seed.py ../../../otbli/results "$W/power_exact_e6a.json"
python3 power_sim_e6a.py ../../../otbli/results "$W/power_sim_e6a.json"
```

Despite the historical filename, `power_exact_e6a.py` computes numerical
estimates. It sums over counts of answers gained and lost for one assumed-
feasible copy under independent questions. It holds selection accuracy
at its measured baseline in the threshold and models fresh bootstrap draws
at confirmation. The calculation also makes the numerical approximations
listed below. Under S1 with the pooled discordance, the resulting power is
0.7505 for 410m and 0.6374 for 1b. Using 1,000,000 simulated answer sets per
model, `power_fixed_seed.py` estimates the effects of using a variable
selection baseline and the fixed bootstrap seed. The corresponding estimates
are 0.7507 and 0.6419. The fixed-seed check uses the question order of
`otbli/otbli/tasks.py`. Task names are sorted before flattening and the
indices of each half are sorted after the stratified split. With bootstrap
seed 99, the resampling counts refer to specific indices. In the earlier
simulation, task order followed the JSON list instead. This correction
affects the numerical simulation only. The observed results are unchanged.

The selection denominator in the fixed-seed check includes the protocol
guard of 1e-8. At the observed baselines the count calculations give the
same cutoffs with or without that guard. Selection needs at least 14 net
gains for 410m and 18 for 1b among the 1,385 selection questions.
The older JSON field `thr_sel` retains its original value without the
guard. Both generators check the effective integer cutoff and use the
guarded threshold for decisions. The seed simulation is a numerical
sensitivity check. It estimates the change from fresh resamples via
paired decisions when the fresh-draw decision probability lies between
1e-7 and 1−1e-7, and assigns zero change outside that range.

**Effect size.** We apply a hypothetical relative gain of 8.8% to the
measured baseline accuracies, using the convention (dup − base)/base of
Eyal et al. (2025). All means use the 2,771 questions, with a zero gain on
the four controls in S1.

| Scenario | 410m | 1b |
|---|---|---|
| S1: BigBench tasks only, pooled over 2771 questions | +2.24 pt | +2.42 pt |
| S2: all 14 tasks | +3.80 pt | +4.04 pt |

**Rule used in the power model.** Selection requires a mean gain above
one percentage point and above the efficiency term expressed in accuracy
points. Confirmation requires a mean gain above one percentage point and a
positive lower endpoint of the paired 95% percentile interval. The power
model omits the candidate search and assumes feasibility. In particular,
it does not estimate power to pass the KL and drift checks.

**Discordance** (fraction of answers whose correctness changes) at γ = 1, from the
E6a paired vectors: 410m 0.0939 and 0.0830 (mean 0.0884); 1b 0.1343 and
0.1141 (mean 0.1242).

**Power at the measured discordance:**

| Scenario | 410m | 1b |
|---|---|---|
| S1 | 0.751 | 0.637 |
| S2 | 0.998 | 0.989 |

With no gain, the false-positive rate is 0.26 % for 410m and 0.21 % for 1b for a single candidate.
The confirmation half alone accepts about 2.3 %.

`power_sim_e6a.py` estimates the same probabilities from 20,000 trials with the
normal approximation to the bootstrap interval, and gives 0.764 and 0.647 under
S1. The numerical sums with that approximation give 0.762 and 0.648. The
approximation accepts about half of the cases in which the lower end of the
bootstrap interval is exactly zero; the rule accepts none of them.

**Direct evidence.** At γ = 1 (full block duplication in our implementation),
the Stage-A selection-half CI₉₅ upper bounds are:

| Model | Blocks | Upper bounds (points) |
|---|---|---|
| 410m | 3, 2, 1 | 0.00, −0.43, −2.24 |
| 1b | 2, 3, 1 | +0.65, −0.87, −10.32 |

Every one is below the derived gain of +2.2–2.4 points.

The code reports McNemar's one-sided test alongside; it is not part of the rule.

**F.3 sensitivity for a fixed hypothetical copy.** From the repository root run

```
python3 -I ot_depth_runs/review/stats/power_sensitivity.py ot_depth_runs
```

This CPU check requires NumPy and SciPy. Compare the output with
[`outputs/power_sensitivity.txt`](outputs/power_sensitivity.txt).
It uses the paired accuracy differences at full duplication for the two Stage B
blocks of each model. Within each task the discordance rate is the fraction of
questions whose correctness changed, averaged over the two blocks. The paired
vectors follow the sorted task names in `otbli/otbli/tasks.py`. For S1 the
hypothesised net gain is 8.8% of baseline accuracy on each BigBench task
and zero on the four controls. Each rate is raised to at least that gain.

| Assumed discordance | 410m | 1b |
|---|---:|---:|
| Uniform, measured across tasks | 0.750513 | 0.637368 |
| Uniform, 20% | 0.385271 | 0.425714 |
| Task-specific (9.45008% and 13.05441% pooled by selection counts) | 0.719726 | 0.613849 |

These are numerical probabilities of both selection and confirmation for
one assumed-feasible candidate under independent questions. They do not
measure power for OT-BLI or the full search. The script checks both uniform
cases against `power_exact_e6a.json`. It follows the numerical conventions of
`power_exact_e6a.py`, holding baseline accuracy fixed in the selection threshold
and modelling fresh bootstrap draws for confirmation. The calculation truncates
gain/loss counts below 420, omits binomial masses at or below 1e-18, approximates
the interpolated percentile decision by a count threshold and uses a normal
decision when the absolute normal lower endpoint is at least 0.012.

## 3. Retention vs efficiency weight (`price_sensitivity.py`, `../../figures/make_price_figure.py`)

Run with:

```
python3 price_sensitivity.py <dir with r1_extract r2_extract r345_extract r4b_extract> price_sensitivity.json
python3 ../../figures/make_price_figure.py price_sensitivity.json price_sensitivity.pdf
```

`price_sensitivity.pdf` is the earlier version of Figure 3. As explained in
Appendix C.3, the script above tests the loss margin at the overall minimum.
For the revised figure, `analysis/price_by_position.py` in the paper's
supplement applies the margin at each position before comparing positions.
Both procedures give the same counts below on these 56 screens.

**Result:** the number of the 56 full-grid screens that retain a gate when λ_eff
is multiplied by m.

| m | Screens retaining a gate |
|---|---|
| 1 | 0 |
| 1/2 | 0 |
| 1/4 | 0 |
| 1/5 | 1 (copy_next@34, pool A; break-even m* = 0.208) |
| 1/10 | 2 (the same cell also on D; m* = 0.101) |
| 1/20 | 3 (and on E; m* = 0.076) |
| m → 0 | 13 |

**Other break-even multipliers:**
- Best barycenter screen (Pythia-1.4b, pool A): m* = 0.032.
- R1b out of sample: m* = 0.142.

**Scaling-law exchange rate** (Kaplan α_N = 0.076, one block = 1/L of the
non-embedding parameters), expressed as m:

| Model | m |
|---|---|
| GPT-2 L | 0.167 |
| Pythia-410m | 0.198 |
| Pythia-1b | 0.191 |
| Pythia-1.4b | 0.178 |
| Pythia-2.8b | 0.168 |

At that rate only copy_next@34 on pool A is retained.

## 4. Cross-pool transfer and paired contrasts

`cross_pool_transfer.py <repo root> <r4b dir> <r345 dir>`: the best
barycenter cell of GPT-2 Large (position and gamma <= 0.1) chosen on three
of the pools A, D, E (E5) and H (R4b) and read on the fourth; also the
paired contrasts between the four constructions of R5 at (F12,F13).
`r5_paired_contrasts.py <r345 dir>/runs/r5_locked_gpt2`: the R5 paired
contrasts alone. Output as run on 2026-12-09: `outputs/cross_pool_transfer.txt`
and `outputs/r5_paired_contrasts.txt`.

## 5. Grid points and the price of the block (`count_points.py`)

In exact arithmetic KL and D_rep are non-negative. A necessary
condition for retention is `−ΔL/(L0 + 1e−8) > 0.5 C_eff + 0.01 gamma^2`.
For comparison the saved summaries use `L0` in the denominator. Some
float32 estimates of KL are slightly negative. Neither difference changed
a decision. The table counts positive-gate records in the extended
pipeline, including repeated settings. It compares each observed relative
reduction to the compute and gate charges alone.

| Screens | Grid points | Above the price | Largest gain/price |
|---|---|---|---|
| Small-gate screens (E2-E5, E7, T; 751 cells) | 5,257 | 0 | 0.32 |
| Full-grid screens R1-R4b (56) | 6,916 | 0 | 0.98 |
| R5 | 40 | 0 | |
| R8 (10 screens) | 1,590 | 0 | 0.00 |
| R10 (10 screens) | 1,439 | 0 | 0.07 |
| R11 (6 screens) | 507 | 0 | 0.19 |
| R12 (7 screens) | 804 | 0 | 0.28 |
| R13 (8 screens) | 624 | 0 | 0.04 |
| Total | 17,177 | 0 | 0.98 |

The closest is `copy_next` at position 34 of GPT-2 Large on pool A at
gamma = 0.75: a gain of 1.80 % of L0 against a price of 1.83 %, before KL and
D_rep are counted. Output: `outputs/count_points.txt`.

## 6. Sensitivity to the other constants of J (`constants_sensitivity.py`)

The verdicts of the 56 full-grid screens, recomputed from the stored records
with the constants of J changed; KL and D_rep as run. No verdict changes when
lambda_KL, lambda_rep or lambda_gamma is set to zero or multiplied by up to
10, one at a time; when eps_KL or eps_rep, as a bound, as a normaliser or
both, is multiplied by 0.05 to 10; or when delta is set anywhere from 0 to 10
times its value. The three weights jointly can be divided by 14. Below 0.069
times their values, and with all three at zero, `copy_next` at position 34 is
retained on pool A and nothing else is. With all four penalty weights halved
and the three bounds doubled no screen retains a gate; at a factor of 4 that
cell is retained on pools A and D. Output: `constants_sensitivity.json` and
`outputs/constants_sensitivity.txt`.

## 7. The terms of J in the two pipelines (`terms_of_J.py`)

Checks of the paper's account of how each pipeline computes the terms of J,
from the stored records:
- the definitions of L0, dL, D_rep and C_eff hold in the records of both
  pipelines; dL equals the mean of the paired per-batch differences in all
  8,230 extended grid points that store both, and the stored J and
  feasibility flags of the reference pipeline follow eq. (3);
- the four cost terms of the reference pipeline per model, and the C_eff of
  the extended pipeline, which is 1-6 % lower where both exist: dividing by
  the expanded model lowers the block share by 2-5 %, and using the parameter
  share for the FLOPs lowers that term by 3 % (GPT-2 Large) and 14-15 %
  (Pythia);
- the drift identity of the four full-scale runs (0.5-2.2 %);
- the price of the block plus the charge on the gate in the reference
  pipeline: none of the 70 grid points of Stage B (cross-check included) or of
  the 80 of E6 is above it (largest gain/price 0.13 and 0.63).

Output: `outputs/terms_of_J.txt`.

## 8. Other numbers of the paper (`paper_numbers.py`)

The script recomputes quantities from the stored files. Some output labels
and diagnostics refer to earlier drafts.

| What | From |
|---|---|
| Price of one block under the scaling laws of Kaplan et al. (2020) and Hoffmann et al. (2022), and what the rule retains at those prices | `price_sensitivity.json`, `../r9/analysis/outputs/r1b_kl_facts.json`, `../../results/R10/` to `R13/` |
| The grid point closest to the price, the copy on pool A at gamma = 0.75: standard error of its loss change, and the KL and drift terms in units of it | `../../runs/r9/r1b_kl/`, `../r1/runs/` |
| The full-grid screens that repeat cells of another one, and the shortfalls and verdicts without them | `../../results/summary.csv`, `../../results/R1/` to `R4b/` |
| `C_eff` relative to the base model instead of the expanded one, and the `C_eff` that the screens recorded: what would change with each | `../../results/ceff.csv`, the stored records of R1-R5, R8 and R10-R13 |
| Two confirmation pools in blocks of four batches: the longest document, and the documents that cross the boundaries of the blocks | `../../runs/r9/pool_tokens/` |
| Llama-3.2-1B grid counts and the copy on the confirmation pool | `../../runs/r8/`, `../r8/results/r8_cells.csv` |
| GPT-2 Large, position 11, pool A: interval of the largest reduction of `copy_next` | `../r345/r345_results.tgz` |
| Pythia: largest reductions on pools H and D; 529 distinct cells, all raising the loss at gamma = 1; their median per model on H | `../r345/r345_results.tgz`, `../r4b_r1b/r4b_r1b_results.tgz` |
| The barycenter on pools A, D, E and H: GPT-2 Large at positions 11, 16, 17 and 18, the base losses on H and D, the rank correlations between pools for Pythia-410m and -1.4b, the slope at position 5 of Pythia-410m | `../../runs/`, the same two archives |
| Pool A: the best cells of Pythia by kind of batch and by kind of text; the loss changes of GPT-2 Large in the two pipelines | `../../runs/`, `../../../otbli/results/small_gamma_gpt2_full/`, the same two archives |
| Trajectory analysis, descriptive inclusive upper tails under uniform permutations (0.978 for R3 and 0.997 for T) | `../../figures/data/trajectory.csv` |
| E6: thresholds in accuracy points, KL and drift at gamma = 1, share of MMLU in the standard suite | `power_exact_e6a.json`, `../../../otbli/results/` |

Output: `paper_numbers.json` and `outputs/paper_numbers.txt`.

## 9. Interval counts and multiplicity (`interval_counts.py`, `multiplicity.py`)

`interval_counts.py` classifies percentile intervals relative to zero
by numerical convolution. Rounding differences down to a grid of spacing
h shifts any resampled mean by at most h, giving quantile bounds up to
numerical error. Grid refinement resolves the classifications without
Monte Carlo variation. The same method gives the two block intervals.

For Table 12, run `python3 reference_intervals.py ../../..` from this
directory. It checks ten records including all five random seeds and
reproduces the one-sided t-test p-values and percentile limits at bootstrap seed 99
for the seven nonzero gates. In the entropic row the empirical upper
endpoint is negative for 59 of the 100 seeds 0 through 99. The conditional
97.5th percentile computed by convolution on the stored lattice is about
−1.80e−6 nats. This check varies Monte Carlo error on the same 40 batches.
See [the reference results](outputs/reference_intervals.txt).

`../r8/analysis/dependence_sensitivity.py` estimates them by resampling.

In R8, the constrained search checks feasibility on the screen and the
additional gates and reproduces all five locked choices. The pointwise
intervals for the four copy-minus-alternative contrasts lie below zero.
Every one of the ten absolute mean differences is below 0.001 nats, so
no pair meets both comparison criteria of R8, Section 7.

`multiplicity.py` uses 10,000,000 joint batch resamples per family.
For R8 (Appendix C.2), the approximate one-sided simultaneous 95%
lower bounds treat batches as independent units and use
the 750 fixed positive-gate points on each pool separately. The script
reads the five `screen.npz` files per pool and checks that the 25 batches
match across constructions. The 90 additional points in `refine.npz`
come from positions chosen using the same FineWeb-Edu batches. The
loss-only search considers all 840 points and the selected candidates
are evaluated on a separate FineWeb-Edu pool.

For FineWeb-Edu the 95th percentile of the maximum centred, re-studentised
statistic is 4.079. The smallest lower bound on ΔL is −4.46 × 10⁻⁴ nats,
above the loss margin of −0.001 nats. The exploratory analysis on H
uses the same 750-point design and no refinement. The smallest bound
there is above −0.027% of observed base loss. H served for exploratory
selection. R14 evaluated the candidates chosen on H on pool H′. Section 10
examines the sensitivity of the FineWeb-Edu bounds to grouping batches.

For the GPT-2 Large max-t tests on pools A, D and E (revised Table 6),
Both max-t implementations use all 245 fixed positive-gate points per
E5 pool before filtering by loss or feasibility. All archived E5 flags
are true. Newer flags can depend on the observed losses, so filtering
would change the tested family. The separate selected-gate correlation
in `maxt_report.json` is undefined when every selected gate is zero.

`../../run_maxt.py` does the same correction with 10,000,000 other resamples
(`../../runs/e5_maxt/maxt_report.json`):

| Pool | Significant grid points of 245, `multiplicity.py` | `run_maxt.py` | p_global, `multiplicity.py` | `run_maxt.py` |
|---|---|---|---|---|
| A | 12 | 12 | 0.0453 | 0.0454 |
| D | 0 | 0 | 0.2380 | 0.2380 |
| E | 102 | 102 | 0.00001 | 0.00001 |

The adjusted p closest to 0.05 is that of position 16 at gamma = 0.1 on pool A: 0.0502
in the first and 0.0503 in the second, with a standard error of 0.00007.

Output: `outputs/interval_counts.txt` and `outputs/multiplicity.txt`.

## 10. Post hoc sensitivity checks

From `ot_depth_runs/`, run

    python3 -I review/stats/sensitivity_checks.py .

The script reads the R8 arrays and summaries, the R14 archive, the CSVs in
`results/` and the two standard-suite reports in `../otbli/results/`. The
captured output in `outputs/sensitivity_checks.txt` uses Python 3.12.16,
NumPy 2.3.5 and SciPy 1.17.0. The default run checks the values reported in the revised paper.
Use `--draws 0` for a quick check without the R8 bootstrap.

- **R8.** Resample the same units jointly across the 750 fixed FineWeb-Edu
  points, resetting seed 0 for each case. Compare individual batches with
  adjacent pairs on the first and last 24 batches (500,000 draws per case).
  For all 25 batches, resample 12 pairs and a singleton at either end
  (200,000 draws per case), recomputing the ratio of sums and its
  cluster-level standard error on each draw. The numbers of lower bounds
  at or below −0.001 nats are 0 versus 7, 0 versus 3 and 1 versus 2,
  respectively. With few groups, re-studentisation can be unstable.
  A separate, deterministic check averages each point's k smallest observed
  differences. Over all 840 FineWeb-Edu points, every equally weighted
  subset of at least three distinct observed batches misses the margin.
  This statement is conditional on the recorded points and batches.
- **R14.** Recompute the 44 cell intervals with paired denominators and
  the original seeds, then assess all 78 contrasts using convolution with
  rounding bounds. The paper's pointwise criterion is met by 23 contrasts,
  and 20 meet the criterion using percentile tails 0.025/78. The counts
  agree for batches and for ten consecutive groups of four. These exploratory
  checks do not supply a finite-sample coverage guarantee.
- **Cost and accuracy.** A hypothetical tied copy removes only the memory
  and parameter charges, holding the FLOP proxy and measured latency fixed.
  No copy wins under this sensitivity. MMLU accuracy pools correct answers
  across all 57 subjects, weighted by question count.

## Appendix checks

Run these five checks from the repository root with Python 3.10 or later,
NumPy, SciPy and pandas. The programs read the archives directly. Leave
Python assertions enabled. Use a single BLAS thread for the grouped check.

```sh
S=ot_depth_runs/review/stats
python3 -I "$S/check_boundaries.py" ot_depth_runs
python3 -I "$S/check_profiles.py" ot_depth_runs
python3 -I "$S/check_transport.py" ot_depth_runs
python3 -I "$S/check_table13.py" .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I "$S/grouped_checks.py" .
```

The [table excerpts](tables.tex) contain the reported entries for Tables
1, 2, 7, 8, 10, 13, 15 and 16 and the packing counts in D.8. The two
programs for Tables 8 and 13 accept an optional `--tables PATH` to check
another copy of the table source. The other comparisons use the archived
observations directly. The corresponding outputs are in [outputs/](outputs/).

| Program | Inputs and interpretation |
|---|---|
| [check_boundaries.py](check_boundaries.py) | C.2. Per-batch counts in `runs/r9/pool_tokens/pool_tokens.json` show that a document crosses each of the nine boundaries between four-batch groups in both C and the FineWeb-Edu confirmation sample. This alone does not establish dependence. |
| [check_profiles.py](check_profiles.py) | D.8. Match 23 positions at gamma 0.1 for each final Pythia model using E2 for A, R4b for D and R4 for H. The Spearman correlations for D–H, D–A and H–A are 0.83, 0.40, 0.45 for 410m and 0.72, 0.32, 0.19 for 1.4b. |
| [check_transport.py](check_transport.py) | D.6 and E. Check 168 printed values in Table 8 and 168 positive scores. Compare R9 batch differences with R5 and R8. Inspect the pre-update marginal diagnostics, zero columns and iteration limits. |
| [check_table13.py](check_table13.py) | F.3. Reconstruct the two candidates per model and task set from Stage A. Check both Stage B grids and all eight Table 13 rows, including feasibility, sign and rounding. The four task files are in `otbli/results/` and its `results_standard_suite/` subdirectory. |
| [grouped_checks.py](grouped_checks.py) | C.3 and D.3–D.6. Enumerate the two E5 partitions, check the R1b fixed gate, the 78 R14 contrasts and confirmation summaries, compare methods at 262 matched settings per gate, and distinguish the two search grids in F.2. The option `--skip-e5` skips the longest step. |

The grouped analyses are post hoc sensitivity checks. With A, D and E in
that order, placing the singleton first gives 6, 0 and 64 E5 detections.
Placing it last gives 0, 0 and 73. For the 78 R14 contrasts and ten groups,
the counts meeting the absolute mean threshold and excluding zero with
adjusted tails of 0.025/78 are 20 with percentile intervals, 14 with
bootstrap-t and 12 with paired t intervals. These counts depend on the
grouping and interval construction. The original max-t results in section 9
use individual batches and can be reproduced separately with
`python3 -I "$S/multiplicity.py" .` on a system supporting fork.

## Reproducing from this repository

The scripts read run outputs only. The re-run outputs are stored as
archives; unpack them into one working directory (bash, from
`ot_depth_runs/`):

    W=$(mktemp -d)
    mkdir -p "$W"/{r2,r345,r4b,r10,r11,r12,r13,r14}_extract
    ln -s "$PWD/review/r1" "$W/r1_extract"
    tar xzf review/r4b_r1b/r4b_r1b_results.tgz -C "$W/r4b_extract"
    for r in r2 r345 r10 r11 r12 r13 r14; do
        tar xzf "review/$r/${r}_results.tgz" -C "$W/${r}_extract"
    done

    python3 -I review/stats/power_sensitivity.py .
    python3 -I review/stats/sensitivity_checks.py .
    python3 review/stats/power_exact_e6a.py ../otbli/results "$W/power_exact_e6a.json"
    python3 review/stats/power_fixed_seed.py ../otbli/results "$W/power_exact_e6a.json"
    python3 review/stats/power_sim_e6a.py ../otbli/results "$W/power_sim_e6a.json"
    python3 review/stats/price_sensitivity.py "$W" "$W/price_sensitivity.json"
    python3 figures/make_price_figure.py "$W/price_sensitivity.json" "$W/price_sensitivity.pdf"
    python3 review/stats/cross_pool_transfer.py .. "$W/r4b_extract" "$W/r345_extract"
    python3 review/stats/r5_paired_contrasts.py "$W/r345_extract/runs/r5_locked_gpt2"
    python3 review/r2/analyze_r2.py "$W/r2_extract" "$W/r2_analysis.json" "$W/r2_summary.csv"
    python3 -I review/stats/count_points.py .. "$W"
    python3 -I review/stats/terms_of_J.py .. "$W"
    python3 -I review/stats/constants_sensitivity.py "$W" "$W/constants_sensitivity.json"
    python3 -I review/stats/paper_numbers.py .. "$W/paper_numbers.json"
    python3 -I review/stats/interval_counts.py ..
    python3 -I review/stats/multiplicity.py ..      # a few minutes
    python3 positive_control_extended.py      # torch must be importable

The earlier reproducibility record lists Python 3.13, NumPy 2.6.0 and
SciPy 1.18.1 for the original analyses. The updated fixed-seed and interval checks,
`power_sensitivity.py` and `sensitivity_checks.py` were run with
Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Compare the reported
statistics with their corresponding outputs. Software versions, rounding
and output paths can affect the text and the last digits.
