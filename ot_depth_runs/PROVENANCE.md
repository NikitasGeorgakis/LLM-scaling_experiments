# Pool provenance

This file documents how every pool under `ot_depth_runs/pools/` was built,
in what order, and -- importantly -- that **`pool_A.jsonl` and
`pool_B.jsonl` exist in two versions** with different SHA-256 hashes across
the experiments in this repository. This is not an error; it is documented
here so a reviewer comparing hashes across run outputs is not misled.

## 1. Original selection/confirmation pools (`pool_A.jsonl`, `pool_B.jsonl`)

Built by `ot_depth_runs/export_pools_jsonl.py`, which decodes the already-
cached, tokenized gpt2-large pool from the `otbli` pipeline
(`otbli/results/pools_gpt2-large_seed1234.pt`) back to text via
`batch_decode`, and writes it in the `{"text": ...}` JSONL format
`otdepth.pack_pool()` expects. This choice -- deriving `pool_A`/`pool_B`
from text rather than re-streaming fresh documents -- was made so their
content matches what the original gpt2-large selection/confirmation runs
actually saw, up to detokenize/re-tokenize rounding.

- `pool_A.jsonl` (selection): 200 docs, SHA-256 `3f0e3eb913846bce...`
- `pool_B.jsonl` (confirmation): 320 docs, SHA-256 `d597032e11588f99...`
- Documents consumed from the source stream: 450 (with a 2x safety margin,
  `SKIP_DOCS=900` was fixed for all pools built after this point). Note: the
  450 are positions in the *shuffled* otbli stream (`otbli/data.py`,
  `shuffle(seed=1234, buffer_size=10_000)`), whereas `make_pools.py` skips 900
  documents of the *unshuffled* stream, so this does **not** guarantee
  disjointness by construction -- see section 3.

**Used by:**
- pool_A (selection): the calibration run at i=11, and E3 (copy_next,
  hard_ot full 35-position screens). Its content is the otbli selection
  split, also used in tokenized form by the otbli gpt2-large runs.
- pool_B (confirmation): never evaluated as a `.jsonl` by `ot_depth_runs`
  (the calibration run and E3 pass no `--confirm-pool`). Its content is the
  `confirmation` split of `otbli/results/pools_gpt2-large_seed1234.pt`
  (verified in R7b: decoding that split reproduces pool_B records [0,320)
  exactly, 320/320, and the selection split reproduces pool_A [0,200),
  200/200). That split was evaluated, in tokenized form, by the otbli
  gpt2-large confirmations: `otbli/results/gpt2_confirmation_f12_f13_g03/`
  (job 4127711, (F12,F13), gamma=0.3) and the locked confirmations in
  `otbli/results/gpt2_baseline_comparison/` (job 4130601). Both report the
  same base confirmation loss, 2.53869485.

## 2. Padding for cross-tokenizer robustness

When E2 (Pythia 410m/1b/1.4b/2.8b) was first attempted against the pools
above, `run_screen.py` failed: `pool /.../pool_A.jsonl: 182967 tokens <
204800; add documents to the pool`. Pythia's tokenizer (GPT-NeoX BPE)
produces fewer tokens than GPT-2's tokenizer for the same text (the pool
was originally sized to exactly fill gpt2-large's token requirement, with
no margin for a different vocabulary).

Fixed via `ot_depth_runs/pad_pools.py`, which appends additional documents
streamed fresh from the same Pile source, starting **after** the 450 docs
already consumed by the original pool_A/pool_B and staying below
`SKIP_DOCS=900` in the shuffled stream. (This was intended to keep C/D/E/G,
built from position 900 onward, disjoint from A and B; but C/D/E/G count
positions in the unshuffled stream, so they are **not** disjoint from A and
B by construction. See section 3 for the direct check.)

- `pool_A.jsonl` extended: +150 docs from stream positions [450, 600) ->
  **350 docs total, new SHA-256 `f252518f92f819ba...`**
- `pool_B.jsonl` extended: +150 docs from stream positions [600, 750) ->
  **470 docs total, new SHA-256 `6147014e080668b647d3af0ae02067c409723a0cf0410a87e0b07a78215e37f6`**
- Next free (unused) stream position after padding: 750 (still 150 below
  the 900 boundary).

Each extension was verified duplicate-free *within its own pool* and
length-distribution-consistent with the pre-existing D_sel/E_sel pools (mean
doc length within ~3% of each other) before being accepted. **The two
extensions are not disjoint from each other:** pool_A records 348, 349 are
identical to pool_B records 320, 321 (found in R7, 2026-11-16). Cause:
`pad_pools.py` skips documents shorter than 200 characters but still counts
them as stream positions, so A's padding consumed more than 150 positions
(at least 152), while B's padding started at 450 + 150 = 600. The ranges
above ([450, 600), [600, 750)) are therefore nominal; A's padding actually
extends to at least position 602, and B's correspondingly beyond 750.
The padded records of pool_B were never evaluated (no candidate passed
selection in E2/E4, so `--confirm-pool` was never reached). The pools are kept
as they are, so that their hashes stay those of the existing runs; any future
use of pool_B as a confirmation pool must exclude records 320 and 321.

With the gpt2-large tokenizer, `pack_pool` never reaches the padding: 25
selection batches consume pool_A records [0,200) and 40 confirmation batches
consume pool_B records [0,320) (R7b check). The padding matters only for
tokenizers that yield fewer tokens (Pythia).

**Used by:** E2 (all 4 Pythia sizes), E4 (Pythia-1.4b, all 9 checkpoints),
and the E5 `poolA` re-screen (`runs/e5_poolA`).

## 3. C_final / D_sel / E_sel / G_pile

Built by `ot_depth_runs/make_pools.py --source "$PILE_SOURCE" --skip-docs
"$SKIP_DOCS"` (SKIP_DOCS=900), fresh Pile documents from the
**unshuffled** stream. They are disjoint from each other by construction
(consecutive, non-overlapping stream ranges), but **not** disjoint from
pool_A/pool_B by construction: A and B come from the shuffled stream
(buffer 10,000), whose positions cannot be compared with these. Checked
directly in R7 (2026-11-16, `review/r6_r7/`): 0 shared documents between
A/B and C/D/E/G by exact hashing; maximal coverage of any A/B record by a
single C--G document is 31.2% of its word 13-grams (licence boilerplate and
a templated Wikipedia stub). Provenance (doc counts,
stream index ranges, SHA-256) for each is recorded automatically in
`pools/manifest.json`.

- `C_final.jsonl`: 3000 docs -- the third pool, reserved for E1 (none of the
  screened constructions cleared the selection objective, so E1 evaluated no
  candidate on it). It served the single evaluations of R1b and R14 and, for
  the cell of R1b, item 3 of R9.
- `D_sel.jsonl`, `E_sel.jsonl`: 1500 docs each -- used in E5 alongside the
  padded pool_A for multiplicity-honest stability testing (`run_maxt.py`).
- `G_pile.jsonl`: 3000 docs -- reserved, not yet consumed by a run in this
  repository as of the last commit.

## 4. F_openwebtext

Built by `ot_depth_runs/make_pools.py --source hf:Skylion007/openwebtext:train`
(no skip needed -- disjoint by dataset, not by stream position). 3000 docs.
Recorded in `pools/manifest.json`. Used for the E7 distribution-shift check:
a full 35-position barycenter screen on gpt2-large, `runs/e7_openwebtext`
(the original design evaluated locked candidates, and none was locked).
0/35 positive gates.

## 5. G_wikitext

Built by the standalone `ot_depth_runs/make_wikitext_pool.py`, not
`make_pools.py`, for two reasons specific to this source:

1. HuggingFace's `wikitext` dataset requires an explicit config name
   (`wikitext-103-raw-v1`) that `make_pools.py`'s `hf:<dataset>[:split[:field]]`
   scheme has no slot for.
2. WikiText-103-raw is not document-per-row the way Pile/OpenWebText are --
   it streams as raw lines (mostly single short paragraphs, with blank-line
   gaps and `" = Article Title = "` headers). Feeding it through
   `make_pools.py`'s per-row logic as-is would treat each short paragraph as
   its own "document"; most would fall under `--min-chars` and be dropped,
   producing a sparse, structurally different pool from the others.

`make_wikitext_pool.py` instead accumulates consecutive non-blank lines into
pseudo-documents until reaching `--target-chars` (default 5000, chosen to
match D_sel/E_sel's ~5400-char mean document length), so the resulting pool
is structurally comparable to the other pools, not just same-format JSONL.

- Source: `wikitext-103-raw-v1`, **train** split (the **test** split was
  tried first and is too small: only 239/3000 docs came out of it at
  `target_chars=5000` -- WikiText-103's test split is ~245K tokens total,
  sized for perplexity benchmarking, not for a 3000-doc pool).
- `G_wikitext.jsonl`: 3000 docs, `target_chars=5000`, `min_chars=200`,
  SHA-256 `ad7de3da82c1eb0b97635cb74114840b7c1f7b0c6bd13dae9703aa344fcc7ec6`.
- Not recorded in `pools/manifest.json` (that file is written only by
  `make_pools.py`); provenance is this section plus the run script's own
  printed SHA-256 at build time.
- Used for the WikiText-103 arm of the E7 distribution-shift check: a full
  35-position barycenter screen on gpt2-large, `runs/e7_wikitext`. 0/35
  positive gates.

Both `pseudo_documents()` runs (building `G_wikitext.jsonl`, and separately
the OpenWebText build for `F_openwebtext.jsonl`) triggered a `Fatal Python
error: PyGILState_Release` / `Aborted (core dumped)` at interpreter
shutdown. Both times this was confirmed harmless: the pool file and its
printed SHA-256 were already complete and written to disk before the crash,
and `sha256sum` on the resulting file matched the printed hash exactly. This
is a known-benign shutdown-time issue in the `datasets`/`pyarrow` streaming
stack, not a data-integrity problem.

## Summary table

| Pool | Docs | Source | In `manifest.json`? | Used by |
|---|---|---|---|---|
| pool_A (orig.) | 200 | decoded from otbli `.pt` cache | No (built by `export_pools_jsonl.py`) | calibration, E3 |
| pool_A (padded) | 350 | orig. + Pile [450,600) | No | E2, E4, E5(poolA), the trajectory test, R1-R3, R5, R9, R10, R12, R13 |
| pool_B (orig.) | 320 | decoded from otbli `.pt` cache | No | otbli gpt2-large confirmations, tokenized (`gpt2_confirmation_f12_f13_g03`, `gpt2_baseline_comparison`) |
| pool_B (padded) | 470 | orig. + Pile [600,750) nominal | No | passed as `--confirm-pool` in E2, E4; never evaluated |
| C_final | 3000 | Pile, skip=900 | Yes | R1b, R14 (single evaluations), R9 item 3 |
| D_sel | 1500 | Pile, skip=900 | Yes | E5, R1, R2, R4b, R9 item 3, R11, R12 |
| E_sel | 1500 | Pile, skip=900 | Yes | E5, R1, R2, R9 item 3, R11, R12 |
| G_pile | 3000 | Pile, skip=900 | Yes | reserved |
| F_openwebtext | 3000 | OpenWebText | Yes | E7 (0/35), R2 |
| G_wikitext | 3000 | WikiText-103-raw-v1, train, pseudo-docs | No (built by `make_wikitext_pool.py`) | E7 (0/35), R2 |

**When citing a hash for pool_A or pool_B, always state which version** (see
each result JSON's own `"pool_sha256"` field, which is authoritative for
that specific run).
