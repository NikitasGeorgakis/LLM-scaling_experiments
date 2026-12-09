# Instructions for Claude Code: R8 (Llama-3.2-1B)

You are helping run experiment R8 for the paper. What R8 is and why:
`review/r8/PLAN.md`. Step overview for the human: `review/r8/RUNBOOK.md`.
The user gives you:
- `r8_llama_package.zip`;
- its expected sha256;
- which steps to run. Default: steps 1–4, then stop.

## Hard rules (unchanged from earlier rounds)

1. **Git.**
   - Work only on branch `reruns-2026-11` of the local `LLM-scaling_experiments`
     clone.
   - Never push. Never commit to `main`.
   - Never use `--force`, `reset --hard`, `clean`, `rebase` or `rm` of any
     tracked or untracked file.
   - **Only add new files.** If a file from the package already exists, stop
     and report it. Do not overwrite it.
2. **Kuma (`georgaki@kuma.hpc.epfl.ch`).**
   - Verify the SSH host key fingerprint as in earlier rounds.
   - Verify the sha256 of every file you copy there before using it.
   - Never delete anything on Kuma.
3. **Hugging Face token.**
   - Never ask for it, read it, print it, copy it or log in on the user's
     behalf.
   - Do not `cat`, `ls -l` the contents of, or `grep` inside
     `~/.cache/huggingface/`.
   - Do not print environment variables matching `*TOKEN*`.
   - The user logs in from his own terminal (RUNBOOK 0.3). If access is
     missing, stop and say so.
4. **Failed checks.**
   - Never change code to make a test or check pass.
   - If anything fails (sha256, tests, prefetch, preflight, a job), stop and
     report the exact output.
   - Any later change must be:
     - a new commit;
     - an appended dated line in `PLAN.md` §11;
     - a regenerated `review/r8/INPUTS.sha256`.
5. **Line endings.**
   - Copy files byte for byte. Do not let editors or git `autocrlf` convert
     them.
   - Kuma gets its files from the zip, never from a Windows working tree.
6. **Large files.**
   - `*.pt` files never go into git or into the chat.
   - Pool `.jsonl` files stay on Kuma; only their manifests are committed.

## Step 1 — verify and commit the plan (laptop)

1. Unzip into a new temporary folder outside the repo.
2. Check the zip's sha256 against the value the user gave you.
3. Check every line of `r8_llama_package/R8_SHA256SUMS`. Its paths are
   relative to `r8_llama_package/ot_depth_runs/`. Use Python's `hashlib` if
   `sha256sum` is missing.
4. In the repo:
   - `git switch reruns-2026-11`;
   - `git status` must be clean; if not, stop and report;
   - `git log -1 --format='%H %cI'`.
5. For each file listed in `R8_SHA256SUMS`, check that the same path does
   not exist under the repo's `ot_depth_runs/`. Then copy it byte for byte,
   creating directories as needed.
6. Run `git status --porcelain`. It must list only those new files: `??` and
   then `A`, with no `M` and no `D`.
7. Commit 1:

   ```
   git add <exactly those files>
   git commit -m "R8: pre-specified plan and code for Llama-3.2-1B (before any run)" \
              -m "PLAN.md sha256: <sha256 of ot_depth_runs/review/r8/PLAN.md>"
   ```

8. Report the commit hash, its ISO time and the sha256 of `PLAN.md`.

## Step 2 — copy to Kuma and run the CPU tests

1. `scp` the zip to `~/r8_upload/` on Kuma. Check its sha256 there, then unzip
   it into `~/r8_upload/` and check the hashes again:

   ```
   cd ~/r8_upload/r8_llama_package/ot_depth_runs && sha256sum -c ../R8_SHA256SUMS
   ```
2. Find the `ot_depth_runs` directory used for R1–R5: it has `otdepth.py`,
   `pools/` and `pools_heldout/`. Call it `$OTD` and report its path.
3. Before copying, check that none of the files listed in `R8_SHA256SUMS`
   exists under `$OTD`. If any target already exists, stop.
4. Copy the files and check them:

   ```
   cd ~/r8_upload/r8_llama_package/ot_depth_runs
   awk '{print $2}' ../R8_SHA256SUMS | xargs cp -n --parents -t "$OTD"
   cd "$OTD" && sha256sum -c ~/r8_upload/r8_llama_package/R8_SHA256SUMS
   ```
5. Report `sha256sum $OTD/otdepth.py`.
   - The package was tested against
     `5c11b92f53891a20efb1b725f8aa11f552e2ac7d78d759d4a920de0f620c84cc`
     (`main` @ b7d6ccf).
   - If it differs, report `diff` against the branch's `otdepth.py` and
     continue only if the tests pass.
6. Install the dependencies:

   ```
   cd $OTD
   source ~/venvs/otbli/bin/activate
   pip install --dry-run pot==0.9.5 pyarrow      # must not touch torch/transformers/numpy
   pip install pot==0.9.5 pyarrow || pip install pot==0.9.7.post1 pyarrow
   python -c "import ot, pyarrow, tokenizers, transformers, torch; print(ot.__version__, transformers.__version__, torch.__version__)"
   ls ~/otbli/otbli/config.py
   ```

   - If the dry run would upgrade or remove torch, transformers or numpy,
     stop and report. The venv is shared with R1–R5.
   - `otdepth.select_gamma` needs `~/otbli/otbli/config.py`. It is already
     present from R1–R5.
7. Run `python test_r8.py 2>&1 | tail -15`. It must end with
   `ALL R8 TESTS PASSED`. Report the P1, P2, V1–V4, D, POOL, E2E and J lines.

## Step 3 — model, pools, input hashes (Kuma login node)

1. Run:

   ```
   cd $OTD && source r8_env.sh
   python prefetch_r8.py --check-only
   ```

   - If the output says `NO ACCESS`, stop: the user must accept the licence or
     log in (RUNBOOK 0.1–0.3).

2. Run:

   ```
   python prefetch_r8.py
   source r8_env.sh && echo "$R8_REV"
   python make_pools_r8.py --pool L_sel=1500 --pool L_conf=1500 --out pools_r8
   ```

   - The prefetch writes `review/r8/r8_manifest.json`.
   - `make_pools_r8.py` must report the dump value `['CC-MAIN-2024-51']` for
     both pools. If streaming fails, re-run it once with `--download`. It
     refuses to overwrite existing pools.
3. Check that `sha256sum pools_heldout/H_sel.jsonl` starts with
   `49cfa7352d9dd336`. If it does not, report it; the Pile job will be
   skipped.
4. Write the input hashes:

   ```
   sha256sum review/r8/PLAN.md otdepth.py r8_constructions.py run_screen_r8.py \
     r8_oos.py r8_preflight.py r8_env.sh pools_r8/L_sel.jsonl \
     pools_r8/L_conf.jsonl pools_heldout/H_sel.jsonl > review/r8/INPUTS.sha256
   ```

   - If H_sel failed the check in item 3, omit it.
5. Copy `review/r8/r8_manifest.json`, `pools_r8/manifest.json` and
   `review/r8/INPUTS.sha256` back to the laptop repo, at the same relative
   paths under `ot_depth_runs/`. Check their sha256.
6. Commit 2: "R8: pinned model revision and pools (before any GPU job)".
   Report the model revision, the pool sha256 values and the commit hash.

## Step 4 — preflight (GPU)

1. From `$OTD`, submit:

   ```
   sbatch r8_preflight.sbatch
   ```

2. Wait for the job to finish (`squeue -u georgaki`, then
   `sacct -j <id> --format=JobID,State,Elapsed`).
3. Check the log `logs/r8_preflight_<id>.out`. It must end with
   `PREFLIGHT PASSED`.
4. **STOP.** Report:
   - the status of each check (V0–V5, V5b) from `review/r8/preflight.json`;
   - `timing`: forward seconds and projected GPU-h per job, against the
     sbatch `--time` limits (OT-DUS 5 h, paper arms 7 h, Pile 8 h);
   - the V5 medians printed in the log: `aligned_over_prev` for the released
     variant, and the numerical-error and not-converged counts.

   Do not submit anything else until the user says so.

## Step 5 — main jobs (only after the user's go)

```
j1=$(sbatch --parsable r8_screen_otdus.sbatch)
j2=$(sbatch --parsable r8_screen_ours.sbatch)
j3=$(sbatch --parsable --dependency=afterok:$j1:$j2 r8_oos.sbatch)
sbatch r8_pile.sbatch        # only if the user approved the optional Pile job
```

- Report the job ids.
- When the jobs are done, check that each log ends with `done in ... s`.
- Check that `V1 ... exact=True ...; rebuild identical=True` appears for
  every arm, and that no log contains `WARNING`.

## Step 6 — analysis and return

1. Run:

   ```
   python review/r8/analyze_r8.py \
     --screen-dirs runs/r8/fwe_sel_otdus,runs/r8/fwe_sel_ours \
     --oos-dir runs/r8/fwe_conf --pile-dir runs/r8/pile_H \
     --preflight review/r8/preflight.json --out review/r8/results
   tar czf r8_results.tgz --exclude='*.pt' runs/r8 review/r8/preflight.json \
     review/r8/results logs/r8_*
   sha256sum r8_results.tgz; du -h r8_results.tgz
   ```

   - Drop `--pile-dir` if the Pile job was not run.
2. Copy `r8_results.tgz` to the laptop and check its sha256.
3. Check that none of the paths in `tar tzf r8_results.tgz` exists under the
   repo's `ot_depth_runs/`. Then unpack it there.
   - Every path in the archive is new: `runs/r8/`, `review/r8/preflight.json`,
     `review/r8/results/` and `logs/r8_*`.
   - Make sure there are no `.pt` files.
4. Commit 3: "R8 results (no .pt)".
5. Report:
   - the verdicts section of `review/r8/results/r8_report.md`;
   - the sha256 and size of `r8_results.tgz`, so the user can upload it to the
     chat.
