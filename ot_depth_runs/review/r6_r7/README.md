# R6 and R7: the order of the runs, and the overlap of the pools

Two checks of 16 November 2026. Neither evaluates a model.

## R6: were the Pythia-1.4b sweeps started before or after the plan?

The analysis plan of the trajectory test (`../../preregistration_trajectory.md`)
concerns Pythia-410m at nine checkpoints. Pythia-1.4b was also run over the same
nine checkpoints, with the code of `pythia_code/`. Our records hold no evaluation
of an intermediate checkpoint of any Pythia model from before the plan was
time-stamped: four jobs of 14 August for Pythia-1.4b stopped before they had
loaded a model, and the sweeps of `pythia_code/` that gave results started after
the plan.

| Time (UTC, 2026) | Event | Source |
|---|---|---|
| 14 August, until 13:57 | the four Pythia sizes screened at their final checkpoint | end times in `pythia_code/logs/` |
| 14 August, 20:14:03 | four jobs for Pythia-1.4b (steps 1000, 8000, 32000 and 72000) ask the Hugging Face Hub for the model, are refused (HTTP 429) and stop; `sacct` gives 10 s | request identifiers in `pythia_code/logs/p14b-step*_40842*.out` |
| **16 August, 01:28:53** | **time stamp of the plan** (SHA-256 `31db7354...`) | `../../preregistration_timestamp.txt` |
| 16 August, 11:20-12:54 | start of the `p14b-loc` jobs, the Pythia-1.4b sweeps | `sacct` |
| 16 August, 13:06:54 | last change of `pythia_code/results/p14b-step512.json` | file time |
| 16 August, 15:22:43 | last change of `trajectory_pythia-1.4b_pile.csv` (see below) | file time |
| 16 August, 16:07:46 | `run_trajectory.py` committed to the repository that preceded this one (`e95a978`) | git |
| submitted after job 4128129, which ended on 23 August | the extended pipeline screens the checkpoints of Pythia-1.4b (E4, job 4155801) and of Pythia-410m (T, job 4161482) | job numbers; the log of job 4128129, `otbli/logs/mistral_allpos_4128129.out` |
| 31 August, 19:25:27 | first commit of this repository (`69cb712`), with that table | git |
| 2 September, 02:57:37 | the plan committed, together with its results (`b4ef594`) | git |

What this evidence can and cannot show:

- The author read the times marked `sacct` from the job records of the cluster
  in November 2026. The output of `sacct` itself is not in the repository.
- A file time shows the last time a file was written, not when a run started.
- Job numbers show the order in which the jobs were submitted, not when they ran.
- The time of a request to the Hub is in its identifier: the eight hexadecimal
  digits after `Root=1-` are the seconds since 1970.
- `pythia_code/logs/trajectory_run.log`, of a sweep that was started by hand, has
  no date. It ends at the first checkpoint, before any result.
- The time stamp of the plan is self-recorded, since the plan entered git only
  with its results. For this reason the paper does not call it a
  pre-registration.
- The plan says "Locked before any evaluation is run". The four Pythia sizes,
  Pythia-410m among them, had been screened before it at their final checkpoint.

`trajectory_pythia-1.4b_pile.csv` was in `otbli/results/` up to tag `v2.3`. It
gives gate 0 and loss change 0 at the nine checkpoints. No job in our records
wrote it, so it is not a result; neither the paper nor any script read it, and
it has been removed. The results of the Pythia-1.4b sweeps are
`pythia_code/results/p14b-step*.json`.

## R7: do the pools overlap?

Checked on the files of the cluster: pools A, B, C_final, D_sel, E_sel, G_pile,
F_openwebtext and G_wikitext. Records are numbered from 0, in file order.

- **Hashes.** All eight files have the SHA-256 recorded in
  `../../pools/manifest.json` or `../../PROVENANCE.md`.
- **Shared documents.** Of the 28 pairs of pools only A and B share documents:
  A[348] is B[320], and A[349] is B[321]. Both lie in the records that were added
  later (`PROVENANCE.md`, Section 2). `pad_pools.py` skips documents shorter than
  200 characters, so the addition to A used more of the stream than the 150
  positions after which the addition to B starts. No run evaluated these
  records of B.
- **Shared text.** Two Pile pools have at most 0.35 % of their sequences of 13
  words in common, mostly licence headers and templates. Pools C, D, E and
  G_pile, which are disjoint by construction, share 0.05-0.17 %.
- **Near-duplicates.** In 143 pairs of documents from different pools, the common
  sequences cover at least half of one of the two. Two are the pairs above; almost
  all others are short source files that consist mostly of a licence header. One
  pair is a real near-duplicate: C_final[110] and G_pile[2301], the same e-mail
  template.
- **A and B against C to G.** These are disjoint by this check and not by
  construction, because A and B come from the shuffled stream and C to G from
  the unshuffled one. No single document of C, D, E or G_pile covers more than
  29.7 % of a record of A (A[190], by D_sel[481]) or 31.2 % of a record of B
  (B[442], by E_sel[51]).
- **What a GPT-2 run reads.** 25 batches use records 0-199 of A and 40 batches
  records 0-319 of B, so the added records are never reached. The records 0-199
  and 0-319 are the decoded pools of the reference pipeline.

| Script | What | Output |
|---|---|---|
| `overlap2.py <pool.jsonl> ...` | documents and 13-word sequences shared by each pair of pools | `overlap3_out.txt` |
| `near.py <pool.jsonl> ...` | near-duplicates | `near_out.txt` |
| `maxcov.py <folder of the pools>` | largest coverage of a record of A or B by one document of C to G | the two values above |
| `packcheck.py <pools_gpt2-large_seed1234.pt> <pool_A.jsonl> <pool_B.jsonl>` | the records that a GPT-2 run reads; needs the tokenized pools of the reference pipeline, which are not in the repository | `packcheck_out.txt` |

The texts are compared as they are, without normalisation. WikiText-103 writes
spaces around its punctuation, so the comparison cannot find the same passage
in a Pile pool.
