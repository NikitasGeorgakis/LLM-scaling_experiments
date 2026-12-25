# Latency of one inserted block for Pythia-1b, Pythia-2.8b and Llama-3.2-1B

`C_eff` counts the latency of the inserted block relative to the model without
it. R2 timed one block for GPT-2 Large (2.68 %), Pythia-410m (3.77 %) and
Pythia-1.4b (3.91 %; `runs/r2_latency/` in `review/r2/r2_results.tgz`). This run
times the other three models of the extended pipeline, so that `C_eff` rests on
a measurement for every model:

    C_eff = 0.75 * param_frac + 0.25 * lat_frac_vs_base

**What.** `measure_latency.py`, unchanged and with R2's settings: 5 batches of
8x1024 tokens, 5 warm-up and 10 timed rounds, float32, medians. The candidate is
`copy_next`, because the latency depends on the size of the block and not on its
weights (R2 found the same 2.68 % for `copy_next` and the barycenter in GPT-2
Large); this avoids the optimal-transport computation.

| Model | Revision | Position | Pool | Output | Latency of one block | C_eff |
|---|---|---|---|---|---|---|
| Pythia-1b | main | 2 (top R2 cell) | `pools/pool_A.jsonl` | `runs/latency_extra/pythia-1b_copy_next_p2.json` | 5.67 % | 0.0497 |
| Pythia-2.8b | main | 1 (top R2 cell) | `pools/pool_A.jsonl` | `runs/latency_extra/pythia-2.8b_copy_next_p1.json` | 3.02 % | 0.0282 |
| Llama-3.2-1B | 4e20de3 (R8) | 7 (first refined position of `copy_next` in R8) | `pools_r8/L_sel.jsonl` | `runs/latency_extra/llama-3.2-1b_copy_next_p7.json` | 5.25 % | 0.0483 |

The job ran on 21 December 2026 (5364167; log
`logs/latency_extra_5364167.out`). The values of all six models are in
`../../results/ceff.csv`, which the analysis scripts read. In the output files,
`lat_frac_vs_base` and `C_eff_vs_base` are these quantities; `lat_frac` and
`C_eff_as_coded` compare two timings that both include the block.

**How.** On the login node: `source r8_env.sh`, `python3 prefetch_latency.py`,
`python3 prefetch_latency.py --verify`; then `sbatch latency_extra.sbatch`. The
job checks `review/latency_extra/INPUTS.sha256` (code and pools of R2 and R8)
and runs offline. The list refers to the code of commit `542a1ca`; check that
commit out to repeat the job.
