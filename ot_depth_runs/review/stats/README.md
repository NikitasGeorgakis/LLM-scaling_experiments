# review/stats — CPU-only checks before submission (2026-12-09; section 4 added 2026-12-10)

No GPU and no new model evaluation: every number below is recomputed from
result files already in this repository.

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

`price_sensitivity.pdf` goes to `paper/figs/`.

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

Checked on 2026-12-10 on a fresh clone of `reruns-2026-11` with this
directory added: `price_sensitivity.json`, `power_sim_e6a.json` and both
files in `outputs/` are reproduced exactly, and `analyze_r2.py` returns the
81 (run, position) rows of `../r2/r2_summary.csv` with the same L0, minimum
of J and shortfall factor.
