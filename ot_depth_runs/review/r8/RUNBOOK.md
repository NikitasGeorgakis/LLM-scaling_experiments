# R8 RUNBOOK — Llama-3.2-1B (σειρά εκτέλεσης)

Τι τρέχει και γιατί: `review/r8/PLAN.md`. Εδώ είναι μόνο το «πώς».
Ποιος κάνει τι: **[Ε]** = εσύ, **[CC]** = Claude Code (με το
`review/r8/CLAUDE_CODE_PROMPT.md`).

Κόστος: ~4.4 GPU-h το κύριο μέρος και +3 GPU-h το προαιρετικό Pile, δηλαδή
περίπου 2–4 CHF.

## 0. Τι χρειάζεται από σένα (μία φορά)

**[Ε] 0.1. Άδεια χρήσης του μοντέλου.**
- Στο huggingface.co, συνδεδεμένος, άνοιξε τη σελίδα `meta-llama/Llama-3.2-1B`.
- Συμπλήρωσε τη φόρμα και αποδέξου το Llama 3.2 Community License.
- Περίμενε το email ή την ένδειξη «You have been granted access». Συνήθως
  έρχεται σε λίγα λεπτά, μερικές φορές σε ώρες.

**[Ε] 0.2. Token.**
- Settings → Access Tokens → Create new token.
- Τύπος **Read**. Αν διαλέξεις fine-grained, ενεργοποίησε μόνο το «Read access to
  contents of all public gated repos you can access».
- Το token **δεν** μπαίνει ποτέ στη συνομιλία, ούτε στο Claude Code, ούτε σε
  αρχείο του repo.

**[Ε] 0.3. Login στο Kuma, από το δικό σου terminal (όχι μέσω Claude Code).**

```bash
ssh georgaki@kuma.hpc.epfl.ch
source ~/venvs/otbli/bin/activate
unset HF_HOME HF_TOKEN                     # το token πάει στο $HOME, όχι στο /scratch
python -c "from huggingface_hub import login; login(add_to_git_credential=False)"
#   -> επικόλλησε το token όταν το ζητήσει (δεν φαίνεται στην οθόνη)
chmod 600 ~/.cache/huggingface/token
ls -l ~/.cache/huggingface/token           # πρέπει να δείχνει -rw-------
```

Το `r8_env.sh` δείχνει στο huggingface_hub πού είναι το token
(`HF_TOKEN_PATH`). Μόνο τα δύο βήματα του login node (prefetch, pools) το
χρειάζονται. Τα GPU jobs τρέχουν offline (`HF_HUB_OFFLINE=1`) και δεν το
χρειάζονται.

**[Ε] 0.4. Δώσε στο Claude Code** το zip και το
`review/r8/CLAUDE_CODE_PROMPT.md` (υπάρχει και στο zip). Πες του:
«εκτέλεσε τα βήματα 1–4 και σταμάτα».

## 1. Επαλήθευση και commit του σχεδίου πριν από οτιδήποτε άλλο [CC]

- Ξεπακετάρισμα σε προσωρινό φάκελο και επαλήθευση του `R8_SHA256SUMS`.
- Αντιγραφή στο `ot_depth_runs/` του `reruns-2026-11`, **μόνο νέα αρχεία**,
  χωρίς overwrite.
- **Commit 1:** «R8: pre-specified plan and code (before any Llama-3.2-1B
  run)». Χωρίς push.
  - Το hash και η ώρα του commit είναι η χρονοσφραγίδα του σχεδίου.
  - Το sha256 του `PLAN.md` καταγράφεται στο commit message.

## 2. Μεταφορά στο Kuma και CPU tests [CC]

- `scp` του zip στο Kuma και έλεγχος του sha256 του zip.
- Ξεπακετάρισμα και ξανά `R8_SHA256SUMS`.
- Αντιγραφή στον φάκελο `ot_depth_runs` του Kuma, αυτόν με τα `pools/` και
  `pools_heldout/` των R1–R5, χωρίς overwrite.
- `pip install pot==0.9.5 pyarrow` στο `~/venvs/otbli`. Αν το POT αποτύχει:
  `pot==0.9.7.post1`, που είναι ισοδύναμο (PLAN §2).
- `python test_r8.py` στο login node (~3–5 λεπτά, CPU).
- **Check:** `ALL R8 TESTS PASSED`. Η πρώτη γραμμή P1 λέει ότι η μεταφορά του
  κώδικα των Cao et al. είναι ακριβής, με `torch.equal`.

## 3. Μοντέλο και pools στο login node [CC]

```bash
source r8_env.sh
python prefetch_r8.py --check-only     # "access OK: ... -> <sha>"
python prefetch_r8.py                  # κατέβασμα ~2.5 GB, έλεγχος sha256, manifest
python make_pools_r8.py --pool L_sel=1500 --pool L_conf=1500 --out pools_r8
sha256sum pools_heldout/H_sel.jsonl    # πρέπει να ξεκινά 49cfa7352d9dd336
sha256sum review/r8/PLAN.md otdepth.py r8_constructions.py run_screen_r8.py \
  r8_oos.py r8_preflight.py r8_env.sh pools_r8/L_sel.jsonl \
  pools_r8/L_conf.jsonl pools_heldout/H_sel.jsonl > review/r8/INPUTS.sha256
```

- Αν το `--check-only` γράψει **NO ACCESS**: δεν έχει εγκριθεί ακόμα η άδεια
  (0.1) ή λείπει το login (0.3). Το Claude Code σταματά και σου το λέει.
- **Commit 2** στο laptop: «R8: pinned model revision and pools (before any
  GPU job)». Περιέχει τα `review/r8/r8_manifest.json`,
  `pools_r8/manifest.json` και `review/r8/INPUTS.sha256`. Τα ίδια τα pools δεν
  μπαίνουν στο git, όπως και τα C–G.

## 4. Preflight (GPU, ~30 λεπτά) [CC]

```bash
sbatch r8_preflight.sbatch
```

- **Check:** στο τέλος του log `PREFLIGHT PASSED`.
- Το Claude Code **σταματά** εδώ και σου στέλνει:
  - V0–V5: pass ή fail;
  - χρόνο forward και προβλεπόμενες GPU-h ανά job, σε σύγκριση με τα όρια
    `--time`;
  - τις διάμεσες τιμές του V5: λόγο ‖aligned‖/‖W1‖ για το released, πόσα plans
    σταμάτησαν σε numerical error.

## 5. Κύρια jobs [Ε δίνει το «go», CC υποβάλλει]

```bash
j1=$(sbatch --parsable r8_screen_otdus.sbatch)
j2=$(sbatch --parsable r8_screen_ours.sbatch)
j3=$(sbatch --parsable --dependency=afterok:$j1:$j2 r8_oos.sbatch)
sbatch r8_pile.sbatch                  # προαιρετικό (exploratory, ~3 GPU-h)
squeue -u georgaki
```

## 6. Ανάλυση και επιστροφή αποτελεσμάτων [CC]

```bash
python review/r8/analyze_r8.py \
  --screen-dirs runs/r8/fwe_sel_otdus,runs/r8/fwe_sel_ours \
  --oos-dir runs/r8/fwe_conf --pile-dir runs/r8/pile_H \
  --preflight review/r8/preflight.json --out review/r8/results
tar czf r8_results.tgz --exclude='*.pt' runs/r8 review/r8/preflight.json \
  review/r8/results logs/r8_*
```

- Τα `.pt` (locked blocks, ~240 MB το καθένα) μένουν στο Kuma και δεν μπαίνουν
  ποτέ στο git.
- **Commit 3** στο laptop: «R8 results», χωρίς `.pt`.
- **[Ε]** Ανέβασε το `r8_results.tgz` (< 30 MB) στη συνομιλία για το κείμενο
  του paper.

## Αν κάτι πάει στραβά

- **Αποτυχία ελέγχου** (tests, sha256, preflight): το Claude Code σταματά και
  αναφέρει. Δεν «διορθώνει» κώδικα για να περάσει ένα test.
- **Κάθε αλλαγή μετά το Commit 1:**
  - γίνεται νέο commit;
  - προσθέτει γραμμή στο PLAN §11 (Amendments), με ημερομηνία, λόγο και
    επίπτωση;
  - ξαναγράφει το `review/r8/INPUTS.sha256` (βήμα 3). Αλλιώς τα jobs αρνούνται
    να τρέξουν, γιατί ελέγχουν αυτό το αρχείο.
- **Timeout σε screen job:** ξαναϋποβάλλεται το ίδιο job με μεγαλύτερο
  `--time` (σημείωση στο §11). Τα runs είναι ντετερμινιστικά.
- **Το `pools_heldout/H_sel.jsonl` δεν βρίσκεται** ή έχει άλλο sha256:
  παράλειψη του `r8_pile.sbatch`. Είναι προαιρετικό.
