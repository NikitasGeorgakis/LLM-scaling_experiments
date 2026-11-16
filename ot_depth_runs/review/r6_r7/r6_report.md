# Αναφορά: χρονολόγηση analysis plan / Pythia-1.4b sweeps (R6) και διορθώσεις στο main.tex

Ημερομηνία: 2026-11-16
Repo: `paper` (branch `master`), κανένα push.

## 1. Commits

| Commit | Ημερομηνία | Μήνυμα |
|---|---|---|
| `245ea8f` | 2026-11-16 20:40 +0200 | A10: correct pre-registration timeline (R6) |
| `0742964` | 2026-11-16 20:56 +0200 | A10/R6: restore timestamp details, fix Limitations |

## 2. Τελικό diff (`0742964`, σε σχέση με `245ea8f`)

```diff
@@ -646,12 +646,13 @@  (§8 Trajectory test)
 gradually removes. We fixed a test of it in a time-stamped analysis plan
-for Pythia-410m (16 August 2026), written after static screens on four Pythia
-sizes; all Pythia-1.4b checkpoint sweeps in our records were run after the
-plan was time-stamped, over its nine checkpoints. The plan was committed
-together with its results; its timestamp is self-recorded rather than
-externally registered.
-% TODO-R6: run sacct for jobs 4082xxx-4086xxx to date the Pythia-1.4b trajectory sweep relative to the plan, and adjust this sentence.
+for Pythia-410m (16 August 2026, 01:28 UTC; document and SHA-256 in the
+repository). The plan was written after static screens on four Pythia sizes;
+all Pythia-1.4b checkpoint sweeps in our records, over the plan's nine
+checkpoints, were started after it was time-stamped (cluster job records).
+The plan was committed to the repository together with its results, so its
+timestamp is self-recorded and not externally verifiable; we therefore do not
+call it a pre-registration.
@@ -870,8 +871,8 @@  (§10 Limitations)
 external pre-registration. The plan was written after static screens on four
-Pythia sizes and a Pythia-1.4b trajectory sweep, and committed together with
-its results. It was executed with one deviation (top position and last
+Pythia sizes (the Pythia-1.4b checkpoint sweeps followed it), and committed
+together with its results. It was executed with one deviation (top position and last
```

Στο LaTeX το «plan’s» γράφτηκε με ASCII απόστροφο (`plan's`).

Το abstract δεν περιείχε τη φράση· λέει μόνο «stated in a time-stamped analysis plan» και έμεινε ως έχει.

## 3. Αναφορές στη σειρά plan/sweep σε όλο το main.tex

Οι φράσεις «trajectory sweep» και «before any evaluation» δεν εμφανίζονται πλέον πουθενά. Οι υπόλοιπες σχετικές θέσεις (αριθμοί γραμμών μετά το `0742964`):

| Γρ. | Κείμενο | Σχόλιο |
|---|---|---|
| 59 | (abstract) «stated in a time-stamped analysis plan is rejected» | Δεν λέει τίποτα για σειρά, ΟΚ |
| 104–105 | (contributions) «a falsification test fixed in a time-stamped analysis plan» | ΟΚ |
| 138–142 | (Related work) «a weaker form of it…, a time-stamped analysis plan that is not externally registered» | ΟΚ, συνεπές |
| 313 | «All constants below were fixed before any full-scale evaluation» | Αφορά σταθερές, όχι το plan· δεν το έχω επαληθεύσει |
| **404–405** | «Fixed on 30 Aug, before any extended experiment» | **Να ελεγχθεί** (βλ. §4.1) |
| 577–580 | (E4) «Nine log-spaced Pythia-1.4b checkpoints… This is a robustness sweep, distinct from the trajectory test» | Δεν λέει πότε έτρεξε· συνεπές |
| 648–655 | (§8) Η νέα διατύπωση | Διορθώθηκε |
| 832–834 | (Discussion) «Register any directional hypothesis externally… A timestamp and hash in one's own repository is weaker evidence.» | ΟΚ |
| 872–874 | (§10 Limitations) «(the Pythia-1.4b checkpoint sweeps followed it)» | Διορθώθηκε |
| 891 | (Reproducibility) «the analysis-plan document with its timestamp» | ΟΚ |
| **1196** | (Errata) «30 Aug: … fixed before any extended experiment» | **Ίδιο θέμα με τη γρ. 404** |

## 4. Θέματα προς έλεγχο

### 4.1 «Fixed on 30 Aug, before any extended experiment» (γρ. 404 και 1196)

- Τα `p14b-loc` jobs έτρεξαν στις 16/8, πριν τις 30/8. Αν θεωρούνται «extended experiments», η δήλωση είναι λάθος.
- Αν το E4 είναι ξεχωριστό, μεταγενέστερο rerun, η δήλωση ισχύει. Η λεζάντα του Πίνακα 10 δείχνει στο `ot_depth_runs/runs/e4_step*/`, και οι φάκελοι αυτοί έχουν τοπική ημερομηνία 31/8.
- Εξαρτάται από το σε ποια runs αναφέρεται το E4· δεν το άλλαξα.

### 4.2 Το `trajectory_pythia-1.4b_pile.csv` δεν ταιριάζει με το «το otbli-traj δεν έτρεξε ποτέ στο Kuma»

- Είναι committed στο `LLM-scaling_experiments/otbli/results/` (πρώτη εμφάνιση στο commit `69cb712`, 2026-08-31 22:25:27 +0300).
- Αντίγραφο υπάρχει στο `Downloads/results-kuma/`. Η παλαιότερη τροποποίηση αντιγράφου είναι 16/8 15:22 UTC.
- Το περιεχόμενο μοιάζει με placeholder: `gamma=0`, `delta_L=0`, `tau=0.5` σε κάθε ένα από τα 9 checkpoints.
- Δεν αντιφάσκει με τη νέα πρόταση (είναι ούτως ή άλλως μετά το plan). Όμως πρέπει να εξηγηθεί η προέλευσή του ή να σημειωθεί ότι δεν είναι αποτέλεσμα, γιατί το repository αναφέρεται ως provenance.

### 4.3 Το ίδιο το έγγραφο του plan

Το `LLM-scaling_experiments/ot_depth_runs/preregistration_trajectory.md` (γρ. 3) λέει «Locked before any evaluation is run.». Το paper τώρα λέει ότι γράφτηκε μετά από static screens. Δεν είναι στο main.tex, αλλά είναι το έγγραφο που παραπέμπει το paper.

## 5. Τεκμήρια χρονολόγησης

### 5.1 Χρονική σειρά (UTC)

Η ζώνη ώρας του μηχανήματος είναι GTB Standard Time, δηλαδή UTC+3 τον Αύγουστο.

| Χρόνος (UTC) | Γεγονός | Πηγή |
|---|---|---|
| 14/8 | Απόπειρα 1.4b, απέτυχε σε 10 s χωρίς αποτελέσματα | sacct (κατά τον χρήστη) |
| **16/8 01:28** | **Time-stamp του analysis plan** | main.tex §8 |
| 16/8 11:20–12:54 | Έναρξη των `p14b-loc` jobs | sacct (κατά τον χρήστη) |
| 16/8 13:06:54 | Τελευταία τροποποίηση `p14b-step512.json` | mtime, `Downloads/pythia_staging/` |
| 16/8 15:22:43 | Τελευταία τροποποίηση `trajectory_pythia-1.4b_pile.csv` | mtime, 7 αντίγραφα |
| 16/8 16:07:46 | `run_trajectory.py` στο repo LLM-scaling (`e95a978`) | git |
| 31/8 19:25:27 | Το `.csv` μπαίνει σε git (`69cb712`, LLM-scaling_experiments) | git |

Το mtime δείχνει την τελευταία εγγραφή, όχι την έναρξη ενός run. Τη σειρά «started after» την επιβεβαιώνουν τα sacct start times.

### 5.2 `git log --all -- '*trajectory*'` στα repos του ScalingPaper

| Repo | Commit | Ημερομηνία | Μήνυμα |
|---|---|---|---|
| LLM-scaling | e95a978 | 2026-08-16 19:07:46 +0300 | Add files via upload |
| LLM-scaling | 972d159 | 2026-08-17 03:21:13 +0300 | Add files via upload |
| LLM-scaling_experiments | 69cb712 | 2026-08-31 22:25:27 +0300 | Initial commit: OT-BLI method + extended screening pipeline |
| LLM-scaling_experiments | d5a3389 | 2026-09-01 14:53:59 +0300 | Fix otbli/: restore missing task-accuracy extension, correct sbatch memory settings |
| LLM-scaling_experiments | b4ef594 | 2026-09-02 05:57:37 +0300 | Pre-registered trajectory test (paper Section 6.5): H1 rejected |
| LLM-scaling_experiments | 4dd94a3 | 2026-09-02 06:40:15 +0300 | Add pythia_code/: third, independent implementation of the same protocol |
| paper | — | — | κανένα αποτέλεσμα |
| training-free-residual-depth-expansion | — | — | κανένα αποτέλεσμα |

Το LLM-scaling δεν περιείχε ποτέ το `.csv`, μόνο τα `scripts/run_trajectory.py` και `slurm/kuma_trajectory.sbatch`.

### 5.3 Αρχεία `trajectory_pythia*` / `*step512*` (Documents, Downloads, Desktop)

Τοπικές ώρες τροποποίησης (UTC+3 τον Αύγουστο, UTC+2 τον Νοέμβριο).

| Τροποποίηση | Μέγεθος | Διαδρομή |
|---|---|---|
| 2026-08-16 16:06:54 | 11195 | Downloads/pythia_staging/pythia_code/results/p14b-step512.json |
| 2026-08-16 18:22:43 | 482 | Desktop/Paper scaling/Mistral+/results/trajectory_pythia-1.4b_pile.csv |
| 2026-08-16 18:22:43 | 482 | Desktop/Paper scaling/pythia/results/trajectory_pythia-1.4b_pile.csv |
| 2026-08-16 18:22:43 | 482 | Desktop/pythia_code/otbli/results/trajectory_pythia-1.4b_pile.csv |
| 2026-08-16 18:22:43 | 482 | Downloads/otbli/results/trajectory_pythia-1.4b_pile.csv |
| 2026-08-16 18:22:43 | 482 | Downloads/otbli_staging/otbli/otbli/results/trajectory_pythia-1.4b_pile.csv |
| 2026-08-16 18:22:43 | 482 | Downloads/otbli_staging/otbli/results/trajectory_pythia-1.4b_pile.csv |
| 2026-08-16 18:22:43 | 482 | Downloads/otbli_staging_v2/otbli/results/trajectory_pythia-1.4b_pile.csv |
| 2026-08-17 13:40:00 | 482 | Downloads/results-kuma/trajectory_pythia-1.4b_pile.csv |
| 2026-08-31 13:48:25 | φάκελος | Downloads/otbli_staging/ot_depth_runs/runs/e4_step512 |
| 2026-08-31 20:40:33 | φάκελος | Desktop/Scaling_experiments/e4_results/e4_step512 |
| 2026-08-31 21:49:38 | φάκελος | Downloads/LLM-scaling_experiments/ot_depth_runs/runs/e4_step512 |
| 2026-09-01 14:52:03 | 482 | Downloads/LLM-scaling_experiments/otbli/results/trajectory_pythia-1.4b_pile.csv |
| 2026-09-02 02:51:52 | φάκελος | Downloads/prereg_staging/ot_depth_runs/runs/prereg410m_step512 |
| 2026-09-02 05:52:02 | φάκελος | Downloads/LLM-scaling_experiments/ot_depth_runs/runs/prereg410m_step512 |
| 2026-09-02 06:38:48 | 11195 | Downloads/LLM-scaling_experiments/pythia_code/results/p14b-step512.json |
| 2026-11-16 04:01:48 | φάκελος | Documents/ScalingPaper/LLM-scaling_experiments/ot_depth_runs/runs/e4_step512 |
| 2026-11-16 04:01:48 | φάκελος | Documents/ScalingPaper/LLM-scaling_experiments/ot_depth_runs/runs/prereg410m_step512 |
| 2026-11-16 04:01:48 | 492 | Documents/ScalingPaper/LLM-scaling_experiments/otbli/results/trajectory_pythia-1.4b_pile.csv |
| 2026-11-16 04:01:48 | 11680 | Documents/ScalingPaper/LLM-scaling_experiments/pythia_code/results/p14b-step512.json |

Σχόλια:
- Και τα 10 αντίγραφα του `.csv` και το committed blob έχουν ίδιο περιεχόμενο (ίδιο sha256 μετά την αφαίρεση των CR, 10 γραμμές). Τα 492 bytes του repo οφείλονται μόνο σε CRLF.
- Τα 7 αντίγραφα στις 18:22:43 έχουν ακριβώς την ίδια ώρα χωρίς κλάσματα δευτερολέπτου. Αυτό συνήθως σημαίνει ότι η ώρα διατηρήθηκε από archive κατά την αποσυμπίεση, άρα είναι πιθανότατα η αρχική ώρα στο cluster.
- Το αντίγραφο του `Downloads/results-kuma` (17/8 13:40) έχει κλάσματα δευτερολέπτου, άρα μοιάζει με νέο download.
- Οι ώρες 2026-11-16 04:01 στα αντίγραφα του Documents δείχνουν μόνο το clone/checkout.
