# Reference pipeline (`otbli`)

The reference implementation of the method, and the experiments that the paper
reports as those of the reference pipeline (Section 4.7 and Appendix F): the
two-stage screen of GPT-2 Large, TinyLlama-1.1B and Mistral-7B, the candidates
that the loss alone proposes, and downstream accuracy (E6a and E6b). The paper's
other screens come from the extended pipeline, `../ot_depth_runs/`, which takes
the constants of the selection rule from `otbli/config.py`.

Section and equation numbers in the comments, and "the paper" there, refer to the
original specification of the method, which is not part of this repository.
*Numbering in code comments* in the top-level `README.md` maps them to the
paper. "Pre-registered" in the code and the logs means fixed in advance and
printed before the run, not registered externally.

## The method

Take two adjacent blocks of a pretrained model. Read their MLP units as two
discrete measures and compute a barycenter of them (entropic optimal
transport); interpolate the other parameters. Insert the resulting block between
the two through a gate, `h -> (1 - gamma) h + gamma G(h)`, and choose `gamma` by
forward passes only. At `gamma = 0` the model is the original one, bit for bit.

## Experiments and where they are

| Experiment | Script | Log (`logs/`) | Results (`results/`) |
|---|---|---|---|
| Two-stage screen under `J`, three models | `run_full_scale.py`, started by `run_all.py` (`slurm/kuma_other_archs.sbatch`) | `otbli-arch2_4087230.out`, `full_scale_*.log` | `full_scale_*.json`, `summary_all.csv` |
| The same rule at the cell that both pipelines share, (F12,F13) of GPT-2 Large | `run_full_scale.py --positions 11` | - | `crosscheck/` |
| Loss alone, every position, gates up to 0.1 | `run_small_gamma_screen.py` | `sgamma_gpt2_4124888.out`, `tinyllama_allpos_4127810.out`, `mistral_allpos_4128129.out` and, after its time limit, `mistral_resume_4129037.out` | `small_gamma_gpt2_full/`, `tinyllama_allpos_corrected/`, `mistral_allpos_corrected/` |
| Loss alone, finer gates at the best position | `run_small_gamma_screen.py` | `tiny_gamma_refine_4128100.out`, `mistral_gamma_refine_4129408.out` | `*_gamma_refine_*/` |
| One evaluation of each of these candidates on the confirmation pool | `run_corrected_confirmation.py` | `gpt2_confirm_4127711.out`, `tiny_confirm_4128111.out`, `mistral_confirm_4129636.out` | `*_confirmation_*/` |
| Six constructions at (F12,F13) of GPT-2 Large, loss alone, each evaluated once | `run_gpt2_baseline_comparison.py` (`slurm/kuma_gpt2_baselines.sbatch`) | `gpt2_baselines_4130601.out` | `gpt2_baseline_comparison/` |
| Downstream accuracy, BigBench set (E6a), Pythia-410m and 1b | `run_task_gate.py` (`slurm/kuma_task_gate.sbatch`) | `otbli-task_4160341.out` | `task_gate_pythia-*.json` |
| Downstream accuracy, standard suite (E6b) | `run_task_gate.py` with the tasks `mmlu arc_challenge hellaswag winogrande` | `otbli-task-std2_4163069.out` | `results_standard_suite/` |

Under `J` (rows 1 and 2), and under the same rule with accuracy in place of the
loss (rows 7 and 8), the selected gate is 0 in every case. Rows 3 to 6 leave out
the cost of the block on purpose. A verdict "confirmed out of sample" in their
logs therefore concerns a candidate that the loss alone proposes, not one that
the rule of the paper keeps (Appendix F.2).

### GPT-2 comparison and confirmation drift

In the archived comparison of six constructions at position 11, both
loss and KL were evaluated on pool B, but `confirmation_rep` reused
selection drift from A. For the seven positive gates this is not a
measurement on B. The three zero gates have zero drift by definition.
The separate entropic confirmation measured drift on B. The archived
`confirmed` flag has no materiality or cost test. For Table 12 the
manuscript uses the paired losses, the 0.001-nat margin and the upper
percentile endpoint. These criteria do not use that flag.

New comparisons recompute drift on the confirmation pool and store
`confirmation_rep_source`. Use the original revision `0c7c26e` to
inspect the former calculation. Run `python3 tests/test_confirmation_drift.py -v`
from this directory for the regression checks. For all archived intervals
and the sensitivity to the bootstrap seed, see
[reference_intervals.py](../ot_depth_runs/review/stats/reference_intervals.py).

These files belong to no result: `logs/otbli-arch2_4087217.out` (the driver of
the node was too old), `logs/otbli-arch2_4087243.out` and
`logs/otbli-arch2_4087244.out` (cancelled at the start), and a trial on two
batches, `logs/sgamma_smoke_4124879.out` with `results/small_gamma_smoke/`.

This pipeline did not screen Pythia by the loss; those screens are in
`../ot_depth_runs/` (E2, E4) and `../pythia_code/`. No result of the paper comes
from `run_trajectory.py`, `run_confirmation.py`, `slurm/kuma_run_all.sbatch` or
`slurm/kuma_trajectory.sbatch`.

## Code

| Path | What |
|---|---|
| `otbli/config.py` | every constant: barycenter, gate grid, tolerances, weights of `J`, margin, pools |
| `otbli/atomize.py`, `otbli/arch.py` | MLP units of GPT-NeoX, GPT-2 and SwiGLU blocks as points, and back (`ARCHITECTURES.md`) |
| `otbli/sinkhorn.py`, `otbli/barycenter.py` | log-domain Sinkhorn; the free-support barycenter |
| `otbli/insertion.py` | the gated insertion, as a forward hook that leaves the base weights untouched |
| `otbli/data.py` | pools: shuffled Pile stream (seed 1234), blocks of 1024 tokens, 25 batches of 8 for selection and 40 for confirmation |
| `otbli/metrics.py`, `otbli/protocol.py` | loss, KL, drift, cost of the block; the two stages and the confirmation |
| `otbli/task_protocol.py`, `otbli/tasks.py` | the same rule with accuracy in place of the loss, through lm-evaluation-harness |
| `otbli/diagnostics.py` | exact recovery at `gamma = 0`, drift identity, matching of the units |
| `scripts/`, `slurm/` | one script for each experiment; job scripts and `setup_kuma.sh`, which prepares the environment, the models and the pools |
| `tests/smoke_test.py` | the whole pipeline on tiny random models |

The pools come from the training split of `monology/pile-uncopyrighted`. They are
stored as tokens in `results/pools_<model>_seed1234.pt`, which are not in the
repository; `scripts/build_pools.py` writes them.

## Commands

Run from this folder. The first two need no GPU.

    pip install -r requirements.txt
    python3 tests/smoke_test.py                # tiny random models, about a minute, no downloads

    # two-stage screen under J
    python3 scripts/run_all.py --models openai-community/gpt2-large \
        TinyLlama/TinyLlama_v1.1 mistralai/Mistral-7B-v0.1 --device cuda --out results

    # loss alone: every position, then finer gates at the best one, then one confirmation (TinyLlama)
    python3 scripts/run_small_gamma_screen.py --model TinyLlama/TinyLlama_v1.1 \
        --out results/tinyllama_allpos_corrected
    python3 scripts/run_small_gamma_screen.py --model TinyLlama/TinyLlama_v1.1 --positions 6 \
        --gamma-grid 0 0.03 0.05 0.075 0.1 0.125 0.15 0.2 0.3 0.5 --out results/tinyllama_gamma_refine_f7_f8
    python3 scripts/run_corrected_confirmation.py --model TinyLlama/TinyLlama_v1.1 --position 6 --gamma 0.05 \
        --pools results/pools_TinyLlama_v1.1_seed1234.pt --out results/tinyllama_confirmation_f7_f8_g005

    # six constructions at (F12,F13) of GPT-2 Large
    sbatch slurm/kuma_gpt2_baselines.sbatch

    # downstream accuracy: E6a, E6b
    python3 scripts/run_task_gate.py --models EleutherAI/pythia-410m EleutherAI/pythia-1b \
        --with-controls --device cuda --limit 200 --batch-size 16 --out results
    python3 scripts/run_task_gate.py --models EleutherAI/pythia-410m EleutherAI/pythia-1b \
        --tasks mmlu arc_challenge hellaswag winogrande --device cuda --limit 200 --out results_standard_suite

Positions are 0-indexed: position `i` is the block to the left of the insertion,
so `--position 6` is the pair (F7,F8). The screens load the confirmation pool but
do not evaluate it. Only the two confirmation scripts and
`run_gpt2_baseline_comparison.py` do, once for each candidate.

## Constants (`otbli/config.py`)

| Group | Values |
|---|---|
| Barycenter | tau = 1/2; eta = 0.05 on the mean-normalised cost; 25 rounds of 80 Sinkhorn iterations |
| Gate grid | 0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.5, 1 |
| Tolerances | KL and drift at most 0.05 |
| Objective | weights 1 (loss), 0.1 (KL), 0.05 (drift), 0.05 (cost, in units of 0.1), 0.01 (`gamma^2`); parameters, FLOPs, memory and latency count 1/4 each in the cost |
| Margin | 1e-3 nats: a gate is kept only if it lowers the loss by more, and confirmed only if on the other pool the mean change is below -1e-3 nats and its 95 % interval below 0 |
| Bootstrap | 2,000 resamples for selection, 10,000 for confirmation |
