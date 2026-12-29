# Commands of E1-E7 and T

The commands of the first experiments with the extended pipeline, in order.
What each one is, and its log, is in the table of `README.md`; the later runs
have their own instructions under `review/`. Run everything from
`ot_depth_runs/`. The runs used one H100 per job on SCITAS Kuma (EPFL).

The job scripts `e*.sbatch` hold the same commands with the paths of the
cluster. To submit them elsewhere, change the partition, the environment and
`HF_HOME` at the top of each.

The commands below run the present code. To repeat a run with the code that
made it, see *Reproducing* in the top-level `README.md`.

## 1. Environment

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## 2. Constants of the selection rule, and tests

`otdepth.py` reads the constants of the rule from `~/otbli/otbli/config.py`, so
that the two pipelines cannot use different ones. Link the `otbli/` folder of
this repository there:

    ln -s "$(cd ../otbli && pwd)" ~/otbli
    python3 test_smoke.py          # tiny random models, CPU, no downloads

## 3. Pools A and B

`pools/pool_A.jsonl` and `pools/pool_B.jsonl` are in the repository, so nothing
has to be run here. They were decoded from the tokenized pools of the reference
pipeline (a `.pt` file that `otbli/scripts/build_pools.py` writes and that is
not in the repository) and then extended (`PROVENANCE.md`, Sections 1 and 2):

    python3 export_pools_jsonl.py --pt ~/otbli/results/pools_gpt2-large_seed1234.pt \
        --model openai-community/gpt2-large --out pools/     # writes both files anew
    python3 pad_pools.py --already-consumed 450              # appends to them: only after the first command

The calibration and E3 ran before the extension, on the first 200 records of
pool A:

    head -n 200 pools/pool_A.jsonl > pools/pool_A_200.jsonl
    # SHA-256 3f0e3eb913846bcec46aaec1252facb102ffbeba1734293e33dbe2e1dac29b87

## 4. Pools C to G

The texts of these pools are not in the repository, except WikiText-103. The
commands rebuild them; compare the hashes with `pools/manifest.json` and, for
WikiText-103, with the file in the repository.

    python3 make_pools.py --source hf:monology/pile-uncopyrighted:train --skip-docs 900 \
        --pool C_final=3000 --pool D_sel=1500 --pool E_sel=1500 --pool G_pile=3000 --out pools/
    python3 make_pools.py --source hf:Skylion007/openwebtext:train \
        --pool F_openwebtext=3000 --out pools/
    python3 make_wikitext_pool.py --split train --out pools/

All Pile pools come from the training split, on which the Pythia models were
trained. Pools from the validation and test splits were built later, for R4
(`make_heldout_pools.sh`).

## 5. Calibration

    python3 run_screen.py --model-key gpt2-large --construction barycenter \
        --pool pools/pool_A_200.jsonl --positions 11 --refine --refine-at 11 \
        --device cuda --out runs/calibration_gpt2_v2

At (F12,F13) and gamma = 0.1 the loss falls by 2.7e-3 nats; the reference
pipeline measures 3.0e-3 there. The selected gate is 0.

## 6. E3: `copy_next` and `hard_ot` on GPT-2 Large

    for C in copy_next hard_ot; do
      python3 run_screen.py --model-key gpt2-large --construction $C \
          --pool pools/pool_A_200.jsonl --refine --device cuda --out runs/e3_$C
    done

A retained gate would be saved in `runs/e3_<construction>/locked/`. None was.

## 7. E1, first step: the rule at (F12,F13)

    python3 build_locked_gpt2.py --pool pools/pool_A.jsonl --device cuda --out runs/locked_gpt2

The script applies the rule to `copy_next`, `hard_ot`, `barycenter` and `naive`
on the full grid and saves a construction only if its gate is positive. All
four gates are 0.

## 8. E1, second step: one evaluation on the untouched pool C

    python3 run_final_pool.py --model-key gpt2-large --pool pools/C_final.jsonl --n-batches 40 \
        --candidates "runs/locked_gpt2/*.pt" "runs/e3_copy_next/locked/*.pt" "runs/e3_hard_ot/locked/*.pt" \
        --pairwise copy_next,hard_ot,barycenter,naive --device cuda --out runs/e1_final

With nothing saved in Sections 6 and 7 there is no candidate, and the script
writes only the base losses. `r5_e1.sbatch` repeats both steps and keeps their
output (R5, `review/r345/`).

## 9. E2: four Pythia sizes

    for M in pythia-410m pythia-1b pythia-1.4b pythia-2.8b; do
      python3 run_screen.py --model-key $M --construction barycenter \
          --pool pools/pool_A.jsonl --refine --confirm-pool pools/pool_B.jsonl \
          --device cuda --out runs/e2_$M
    done

## 10. E4: nine checkpoints of Pythia-1.4b

    for S in step512 step1000 step2000 step4000 step8000 step16000 step32000 step64000 step143000; do
      python3 run_screen.py --model-key pythia-1.4b --revision $S --construction barycenter \
          --pool pools/pool_A.jsonl --refine --confirm-pool pools/pool_B.jsonl \
          --device cuda --out runs/e4_$S
    done

## 11. E5: the same screen on three pools, and the max-t test

    python3 run_screen.py --model-key gpt2-large --construction barycenter \
        --pool pools/pool_A.jsonl --refine --device cuda --out runs/e5_poolA
    for P in D E; do
      python3 run_screen.py --model-key gpt2-large --construction barycenter \
          --pool pools/${P}_sel.jsonl --device cuda --out runs/e5_pool$P
    done
    python3 run_maxt.py --records runs/e5_poolA/screen.npz runs/e5_poolD/screen.npz \
        runs/e5_poolE/screen.npz --out runs/e5_maxt      # CPU only, about ten minutes per pool

## 12. E6: downstream accuracy

Run with the reference pipeline: `../otbli/README.md`.

## 13. E7: OpenWebText and WikiText-103

    python3 run_screen.py --model-key gpt2-large --construction barycenter \
        --pool pools/F_openwebtext.jsonl --refine --device cuda --out runs/e7_openwebtext
    python3 run_screen.py --model-key gpt2-large --construction barycenter \
        --pool pools/G_wikitext.jsonl --refine --device cuda --out runs/e7_wikitext

## 14. T: the trajectory test on nine checkpoints of Pythia-410m

    for S in step512 step1000 step2000 step4000 step8000 step16000 step32000 step64000 step143000; do
      python3 run_screen.py --model-key pythia-410m --revision $S --construction barycenter \
          --pool pools/pool_A.jsonl --refine --device cuda --out runs/prereg410m_$S
    done
    python3 prereg_trajectory_test.py > prereg_trajectory_test_output.txt

These screens stop at gamma = 0.1, whereas the plan
(`preregistration_trajectory.md`) selects the position at gamma = 1. R3
(`review/r345/`) repeats them on the full grid, as the plan says.

## 15. `C_eff` and `J`

    python3 -I results/make_results.py --check

computes `C_eff`, `J` and the verdict of every grid point of every screen from
the stored records (`results/README.md`). It needs NumPy only.
