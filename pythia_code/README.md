# Third implementation, for Pythia

An implementation of the method for Pythia (GPT-NeoX), written separately from
`otbli/` and `ot_depth_runs/` and used to cross-check them. The paper refers to
it only in Appendix D.9: its runs are the earlier ones that the appendix sets
against the analysis plan of the trajectory test. Their order in time is in
`../ot_depth_runs/review/r6_r7/README.md`.

Section and equation numbers in the comments, and "the paper" there, refer to an
earlier version of the specification of the method, which is not part of this
repository. *Numbering in code comments* in the top-level `README.md` maps them
to the paper.

## What it does

1. **Selection** (`pythia_select.py`): every insertion position is evaluated at
   gamma = 1. At the best two, the rule of the paper chooses the gate: the full
   grid, the tolerances on KL and drift, the objective `J` with the cost of the
   block, and one refinement.
2. **Confirmation** (`pythia_confirm.py`): a retained gate is evaluated once on
   the other half of the text.

The text is `NeelNanda/pile-10k`, a sample of the Pile, split in two halves: 25
batches of 8 x 1024 tokens for selection and 40 for confirmation. The constants
are those of the paper; each run prints them first.

## What was run (August 2026)

| Runs | Outcome | Records | Logs (`logs/`) |
|---|---|---|---|
| Pythia-410m, 1b, 1.4b and 2.8b at the final checkpoint | gate 0 for all four, so there was nothing to confirm | `results/sel_*.json`, `results/conf_pythia-*.json` | `pythia-410m_4082872.out`, `pythia-1b_4082873.out` (and a first run, `p1b_4082817.out`), `pythia-1.4b_4082874.out`, `pythia-2.8b_4083183.out` |
| Pythia-1.4b at nine checkpoints, steps 512 to 143000 | gate 0 at every checkpoint | `results/p14b-step*.json` | `p14b-loc-40864*` (step 512 ran twice) |
| one confirmation of the candidate that the loss alone proposes: Pythia-1.4b, position 1, gamma = 0.01 | not confirmed: the loss changes by +4.6e-6 nats, 95 % interval [-3.5e-6, +1.2e-5], one-sided p = 0.87 | `results/conf_secondary_pythia-1.4b.json` | - |

The other logs are of attempts that evaluated nothing:

- `p14b-step1000_4084203.out`, `p14b-step8000_4084204.out`,
  `p14b-step32000_4084205.out`, `p14b-step72000_4084206.out` and
  `p14b-loc-4086257.*`: the checkpoint was not in the cache, and the Hugging Face
  Hub refused the download (HTTP 429, too many requests);
- `download_4084220.out`: a download of the same four checkpoints, which failed as
  well;
- `pythia-2.8b_4082875.out`: the job ran out of memory and was repeated;
- `trajectory_run.log`: a sweep started by hand; the log ends at its first
  checkpoint, before any result.

## Commands

    bash setup_env.sh                          # once: environment on the cluster
    python3 test_integration.py                # tiny random model, CPU, no downloads
    python3 pythia_prefetch.py                 # models and texts, on a node with network
    bash submit_all.sh                         # the four sizes, one job each
    for S in step512 step1000 step2000 step4000 step8000 step16000 step32000 step64000 step143000; do
      sbatch slurm_pythia_rev.sh $S            # Pythia-1.4b at one checkpoint
    done
    python3 summarize.py                       # table of the confirmations
    python3 analyze_existing.py                # what the loss alone would choose
    python3 confirm_secondary.py --selection results/sel_pythia-1.4b_pile.json \
        --position 1 --gamma 0.01 --out results/conf_secondary_pythia-1.4b.json

## Files

| File | What |
|---|---|
| `pythia_wrapper.py` | loads the model; gated insertion through a forward hook; losses, KL, drift, latency |
| `pythia_barycentric.py` | the barycenter of two layers (log-domain Sinkhorn), the baselines, the matching diagnostic |
| `pythia_gate.py` | grid, tolerances, `C_eff`, `J`, tie-break and refinement |
| `pythia_data.py` | the text and its two halves |
| `pythia_stats.py` | paired statistics, bootstrap intervals, the confirmation rule |
| `pythia_select.py`, `pythia_confirm.py` | the two stages |
| `confirm_secondary.py`, `pick_lossonly.py`, `analyze_existing.py` | the candidate that the loss alone proposes |
| `summarize.py` | table of the results |
| `pythia_prefetch.py`, `setup_env.sh`, `slurm_pythia.sh`, `slurm_pythia_rev.sh`, `submit_all.sh` | downloads, environment and jobs |
| `test_integration.py` | tests on a tiny random GPT-NeoX model |

The layers that a selection saves (`*.layer.pt`) are not in the repository.
