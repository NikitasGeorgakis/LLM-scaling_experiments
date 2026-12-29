# review/stats — CPU-only checks (December 2026)

No GPU and no new model evaluation: every number below is recomputed from
result files already in this repository. `C_eff` is that of
`../../results/ceff.csv`. The *full-grid screens* are the 56 screens of R1,
R2, R3, R4 and R4b.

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

Run with:

```
python3 power_exact_e6a.py otbli/results power_exact_e6a.json
python3 power_fixed_seed.py otbli/results power_exact_e6a.json > outputs/power_fixed_seed.txt
python3 power_sim_e6a.py otbli/results power_sim_e6a.json
```

The paper gives the values of `power_exact_e6a.py`, which sums over the
distribution of the answers gained and lost and uses the bootstrap interval of
the rule. It makes two simplifications. The resamples are drawn afresh for every
set of answers, whereas the rule draws them with a fixed seed, and the base
accuracy in the threshold of the selection stays at its measured value, whereas
the rule takes it from the selection half at hand. `power_fixed_seed.py` removes
both by simulation, for S1 at the measured discordance and with 1,000,000 sets of
answers per model: 0.7505 for 410m and 0.6419 for 1b, against the exact 0.7505 and
0.6374. Either way the values of the paper are 0.75 and 0.64.

**Effect size.** Eyal et al. (2025) report relative changes of +8.8 %, i.e.
(dup − base)/base. Applied to the E6a base accuracies:

| Scenario | 410m | 1b |
|---|---|---|
| S1: BigBench tasks only, pooled over 2771 questions | +2.24 pt | +2.42 pt |
| S2: all 14 tasks | +3.80 pt | +4.04 pt |

**Rule.** As in `otbli/otbli/task_protocol.py`:
- Selection: mean gain above 1 point and above the efficiency term of J.
- Confirmation: mean gain above 1 point and bootstrap CI₉₅ lower bound above 0.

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
S1. The exact values with that approximation are 0.762 and 0.648. The
approximation accepts about half of the cases in which the lower end of the
bootstrap interval is exactly zero; the rule accepts none of them.

**Direct evidence.** At γ = 1 (full duplication, the setting of Eyal et al.),
the Stage-A selection-half CI₉₅ upper bounds are:

| Model | Blocks | Upper bounds (points) |
|---|---|---|
| 410m | 3, 2, 1 | 0.00, −0.43, −2.24 |
| 1b | 2, 3, 1 | +0.65, −0.87, −10.32 |

Every one is below the derived gain of +2.2–2.4 points.

The code reports McNemar's one-sided test alongside; it is not part of the rule.

## 3. Retention vs efficiency weight (`price_sensitivity.py`, `make_price_figure.py`)

Run with:

```
python3 price_sensitivity.py <dir with r1_extract r2_extract r345_extract r4b_extract> price_sensitivity.json
python3 make_price_figure.py price_sensitivity.json price_sensitivity.pdf
```

`price_sensitivity.pdf` is the paper's figure of the price of compute.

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

Since KL and D_rep are non-negative, a gate can be retained only where
-dL/L0 exceeds 0.5 C_eff + 0.01 gamma^2, the price of the block plus the
charge on the gate; the scripts and the table call this sum the price. The
script counts the grid points (position, gamma > 0) at which the extended
pipeline applied the rule, and those above that price:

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

Numbers that no other script prints. The script recomputes each from the stored
files and compares it with the value in the paper:

| What | From |
|---|---|
| Price of one block under the scaling laws of Kaplan et al. (2020) and Hoffmann et al. (2022), and what the rule retains at those prices | `price_sensitivity.json`, `../r9/analysis/outputs/r1b_kl_facts.json`, `../../results/R10/` to `R13/` |
| Llama-3.2-1B: simultaneous 95 % lower bounds, number of grid points, the copy out of sample, distance of the fused OT-DUS projections from half the next block | `../../runs/r8/`, `../r8/results/r8_cells.csv` |
| GPT-2 Large on pool H: positions and grid points left after the correction for the maximum | `../r4b_r1b/r4b_r1b_results.tgz` |
| Pythia: largest reductions on pools H and D; 529 distinct cells, all raising the loss at gamma = 1 | `../r345/r345_results.tgz`, `../r4b_r1b/r4b_r1b_results.tgz` |
| Trajectory test: exact one-sided p-values | `../../figures/data/trajectory.csv` |
| E6: thresholds in accuracy points, KL and drift at gamma = 1, share of MMLU in the standard suite | `power_exact_e6a.json`, `../../../otbli/results/` |

Output: `paper_numbers.json` and `outputs/paper_numbers.txt`.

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

    python3 review/stats/power_exact_e6a.py ../otbli/results "$W/power_exact_e6a.json"
    python3 review/stats/power_fixed_seed.py ../otbli/results "$W/power_exact_e6a.json"
    python3 review/stats/power_sim_e6a.py ../otbli/results "$W/power_sim_e6a.json"
    python3 review/stats/price_sensitivity.py "$W" "$W/price_sensitivity.json"
    python3 review/stats/make_price_figure.py "$W/price_sensitivity.json" "$W/price_sensitivity.pdf"
    python3 review/stats/cross_pool_transfer.py .. "$W/r4b_extract" "$W/r345_extract"
    python3 review/stats/r5_paired_contrasts.py "$W/r345_extract/runs/r5_locked_gpt2"
    python3 review/r2/analyze_r2.py "$W/r2_extract" "$W/r2_analysis.json" "$W/r2_summary.csv"
    python3 -I review/stats/count_points.py .. "$W"
    python3 -I review/stats/terms_of_J.py .. "$W"
    python3 -I review/stats/constants_sensitivity.py "$W" "$W/constants_sensitivity.json"
    python3 -I review/stats/paper_numbers.py .. "$W/paper_numbers.json"
    python3 positive_control_extended.py      # torch must be importable

Checked on 28 December 2026 with Python 3.13, NumPy 2.6.0 and SciPy 1.18.1:
these commands reproduce exactly the stored files of this directory
(`power_exact_e6a.json`, `power_sim_e6a.json`, `price_sensitivity.json`,
`constants_sensitivity.json`, `paper_numbers.json` and the texts in
`outputs/`), `../r2/r2_summary.csv` and
`../../positive_control_extended_output.txt`. The same holds for
`../../results/make_results.py`, for `../../figures/make_figures.py` (the files
in `../../figures/data/`), for the text outputs of `../r8/analysis/` and
`../r9/analysis/`, and for `../r8/analyze_r8.py` apart from its time stamp and
the figures that it draws if matplotlib is installed.
