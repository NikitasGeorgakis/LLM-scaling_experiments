# review/stats — CPU-only checks before submission (2026-12-09; section 4 added 2026-12-10, sections 5-7 on 2026-12-18)

No GPU and no new model evaluation: every number below is recomputed from
result files already in this repository. The paper calls the 56 re-run
screens the full-grid screens.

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

## 2. E6a power simulation (`power_sim_e6a.py`)

Run with:

```
python3 power_sim_e6a.py otbli/results power_sim_e6a.json
```

**Effect size.** Eyal et al. (2025) report relative changes of +8.8 %, i.e.
(dup − base)/base. Applied to the E6a base accuracies:

| Scenario | 410m | 1b |
|---|---|---|
| S1: BigBench tasks only, pooled over 2771 questions | +2.24 pt | +2.42 pt |
| S2: all 14 tasks | +3.80 pt | +4.04 pt |

**Rule simulated.** As in `otbli/otbli/task_protocol.py`:
- Selection: mean gain above 1 point and above the efficiency term of J.
- Confirmation: mean gain above 1 point and bootstrap CI₉₅ lower bound above 0.

**Discordance** (fraction of answers whose correctness changes) at γ = 1, from the
E6a paired vectors: 410m 0.0939 and 0.0830 (mean 0.0884); 1b 0.1343 and
0.1141 (mean 0.1242).

**Power at the measured discordance (20,000 trials):**

| Scenario | 410m | 1b |
|---|---|---|
| S1 | 0.764 | 0.647 |
| S2 | 0.998 | 0.989 |

With no gain, the false-positive rate is 0.27 % for 410m and 0.25 % for 1b for a single candidate.
The confirmation half alone accepts about 2.6–2.7 %.

**Direct evidence.** At γ = 1 (full duplication, the setting of Eyal et al.),
the Stage-A selection-half CI₉₅ upper bounds are:

| Model | Blocks | Upper bounds (points) |
|---|---|---|
| 410m | 3, 2, 1 | 0.00, −0.43, −2.24 |
| 1b | 2, 3, 1 | +0.65, −0.87, −10.32 |

Every one is below the derived gain of +2.2–2.4 points.

**Paper vs code.** The paper text described the accuracy-domain
confirmation as a one-sided McNemar test, but the code uses mean > δ and
bootstrap CI lower bound > 0, and reports McNemar alongside. The paper now
describes the code's rule.

## 3. Retention vs efficiency weight (`price_sensitivity.py`, `make_price_figure.py`)

Run with:

```
python3 price_sensitivity.py <dir with r1_extract r2_extract r345_extract r4b_extract> price_sensitivity.json
python3 make_price_figure.py price_sensitivity.json price_sensitivity.pdf
```

`price_sensitivity.pdf` goes to `paper/figs/`. On 2026-12-18 the figure title
was changed to the paper's name for these screens ("56 full-grid screens");
the data and the plot are unchanged.

**Result:** the number of the 56 re-run screens that retain a gate when λ_eff is
multiplied by m.

| m | Screens retaining a gate |
|---|---|
| 1 | 0 |
| 1/2 | 0 |
| 1/4 | 1 (copy_next@34, pool A; break-even m* = 0.283) |
| 1/10 | 3 (same cell on A, D, E) |
| 1/20 | 4 |
| m → 0 | 13 |

**Other break-even multipliers:**
- Best barycenter screen (Pythia-1.4b, pool A): m* = 0.044.
- R1b out of sample: m* = 0.193.

**Scaling-law exchange rate** (Kaplan α_N = 0.076, one block = 1/L of the
non-embedding parameters), expressed as m:

| Model | m |
|---|---|
| GPT-2 L | 0.227 |
| Pythia-410m | 0.280 |
| Pythia-1b | 0.267 |
| Pythia-1.4b | 0.245 |
| Pythia-2.8b | 0.229 |

At that rate only copy_next@34 on pool A is retained.

**Side finding (Gap 3 wording).** The as-run latency term is not exactly
zero in every cell. It is positive (timing noise) in 14–22 % of the cells and at most
0.08 %, against 2.7–3.9 % measured against the base model. The paper and the
errata now say "zero in most cells and below 0.1 % in the rest".

## 4. Cross-pool transfer and paired contrasts (added 2026-12-10)

`cross_pool_transfer.py <repo root> <r4b dir> <r345 dir>`: the best
barycenter cell of GPT-2 Large (position and gamma <= 0.1) chosen on three
of the pools A, D, E (E5) and H (R4b) and read on the fourth; also the
paired contrasts between the four constructions of R5 at (F12,F13).
`r5_paired_contrasts.py <r345 dir>/runs/r5_locked_gpt2`: the R5 paired
contrasts alone. Output as run on 2026-12-09: `outputs/cross_pool_transfer.txt`
and `outputs/r5_paired_contrasts.txt`.

## 5. Grid points and the price of the block (`count_points.py`, 2026-12-18)

Since KL and D_rep are non-negative, a gate can be retained only where
-dL/L0 exceeds 0.5 C_eff + 0.01 gamma^2, the price of the block. The script
counts the grid points (position, gamma > 0) at which the extended pipeline
applied the rule, and those above that price:

| Screens | Grid points | Above the price |
|---|---|---|
| First screens (E2-E5, E7, T; 751 cells) | 5,257 | 0 (largest gain/price 0.43) |
| Full-grid screens R1-R4b (56) | 6,916 | 5 |
| R5 | 40 | 0 |
| R8 (10 screens) | 1,590 | 0 |
| Total | 13,803 | 5 |

The five are `copy_next` at position 34 of GPT-2 Large: pool A at
gamma = 0.5, 0.75 and 1, pool D at 0.4 and 0.5. There 2 KL + D_rep is 23.5
to 314 times the remaining margin. Output: `outputs/count_points.txt`.

## 6. Sensitivity to the other constants of J (`constants_sensitivity.py`, 2026-12-18)

The verdicts of the 56 full-grid screens, recomputed from the stored records
with the constants of J changed; KL and D_rep as run. No verdict changes when
lambda_KL, lambda_rep or lambda_gamma is set to zero or multiplied by up to
10, one at a time; when eps_KL or eps_rep, as a bound, as a normaliser or
both, is multiplied by 0.05 to 10; or when delta is set anywhere from 0 to 10
times its value. The three weights jointly can be divided by 8. Below 0.1125
times their values `copy_next` at position 34 is retained on pool A, and
with all three at zero also on pool D. With all four penalty weights halved
and the three bounds doubled no screen retains a gate; at a factor of 4 the
same two do. Output: `constants_sensitivity.json` and
`outputs/constants_sensitivity.txt`.

## 7. The terms of J in the two pipelines (`terms_of_J.py`, 2026-12-18)

Checks of the paper's account of how each pipeline computes the terms of J,
from the stored records:
- the definitions of L0, dL, D_rep and C_eff hold in the records of both
  pipelines; dL equals the mean of the paired per-batch differences in all
  8,230 extended grid points that store both, and the stored J and
  feasibility flags of the reference pipeline follow eq. (3);
- the four cost terms of the reference pipeline per model, and the C_eff of
  the extended pipeline, which is 27-33 % lower where both exist: dividing by
  the expanded model lowers the block share by 2-5 %, using the parameter
  share for the FLOPs by 3 % (GPT-2 Large) and 14-15 % (Pythia), and the
  latency counts as zero;
- the drift identity of the four full-scale runs (0.5-2.2 %);
- the price of the block in the reference pipeline: none of the 70 grid
  points of Stage B (cross-check included) or of the 80 of E6 is above it
  (largest gain/price 0.13 and 0.63).

Output: `outputs/terms_of_J.txt`.

## Reproducing from this repository

The scripts read run outputs only. The re-run outputs are stored as
archives; unpack them into one working directory (bash, from
`ot_depth_runs/`):

    W=$(mktemp -d)
    mkdir -p "$W/r2_extract" "$W/r345_extract" "$W/r4b_extract"
    ln -s "$PWD/review/r1" "$W/r1_extract"
    tar xzf review/r2/r2_results.tgz -C "$W/r2_extract"
    tar xzf review/r345/r345_results.tgz -C "$W/r345_extract"
    tar xzf review/r4b_r1b/r4b_r1b_results.tgz -C "$W/r4b_extract"

    python3 review/stats/power_sim_e6a.py ../otbli/results "$W/power_sim_e6a.json"
    python3 review/stats/price_sensitivity.py "$W" "$W/price_sensitivity.json"
    python3 review/stats/make_price_figure.py "$W/price_sensitivity.json" "$W/price_sensitivity.pdf"
    python3 review/stats/cross_pool_transfer.py .. "$W/r4b_extract" "$W/r345_extract"
    python3 review/stats/r5_paired_contrasts.py "$W/r345_extract/runs/r5_locked_gpt2"
    python3 review/r2/analyze_r2.py "$W/r2_extract" "$W/r2_analysis.json"
    python3 -I review/stats/count_points.py .. "$W"
    python3 -I review/stats/terms_of_J.py .. "$W"
    python3 -I review/stats/constants_sensitivity.py "$W" "$W/constants_sensitivity.json"
    python3 positive_control_extended.py      # torch must be importable

Checked on 2026-12-10 on a fresh clone of `reruns-2026-11` with this
directory added: `price_sensitivity.json`, `power_sim_e6a.json` and both
files in `outputs/` are reproduced exactly, and `analyze_r2.py` returns the
81 (run, position) rows of `../r2/r2_summary.csv` with the same L0, minimum
of J and shortfall factor.

Checked on 2026-12-18 on a fresh clone with sections 5-7 added: the outputs
of `count_points.py`, `terms_of_J.py` and `constants_sensitivity.py`
(stdout and JSON) and `../../positive_control_extended_output.txt` are
reproduced exactly; `price_sensitivity.json` too.
