# R7: Ακεραιότητα και επικάλυψη των pools (cluster copies)

Ημερομηνία: 2026-11-16
Είσοδος: `~/Documents/ScalingPaper/kuma_pools/` (8 αρχεία `.jsonl`, χωρίς δικό του `manifest.json`)
Αναφορές σύγκρισης: `LLM-scaling_experiments/ot_depth_runs/pools/manifest.json`, `ot_depth_runs/PROVENANCE.md`, R1 `summary.json` (job 4974696)

Κανένα αρχείο στα pools δεν άλλαξε. Τα sha256 όλων των αρχείων ελέγχθηκαν πριν και μετά από κάθε run (`sha256sum -c`: OK). Δεν έγινε commit.

## 0. Περίληψη

- **Ακεραιότητα:** και τα 8 pools ταιριάζουν με την τεκμηριωμένη τους προέλευση. Τα C/D/E/F/G_pile ταιριάζουν με το `manifest.json`. Το pool_A είναι ακριβώς το `f252518f…` του R1. Τα pool_B και G_wikitext ταιριάζουν με τα sha256 του `PROVENANCE.md`.
- **Κοινά έγγραφα:** υπάρχει ακριβώς **ένα** ζεύγος pools με κοινά έγγραφα, το **pool_A × pool_B**, με 2 έγγραφα: `A[348]=B[320]` και `A[349]=B[321]`. Η αιτία είναι σχεδόν σίγουρα σφάλμα στο `pad_pools.py` (§5).
- **Ίδια πηγή:** τα C/D/E/G_pile είναι διαδοχικά, μη επικαλυπτόμενα κομμάτια της ίδιας **unshuffled** ροής Pile, άρα είναι disjoint εκ κατασκευής, και επιβεβαιώνεται: 0 κοινά έγγραφα. Τα pool_A/pool_B προέρχονται από το ίδιο dataset, αλλά από **shuffled** ροή (seed 1234, buffer 10 000).
  - Οι «θέσεις ροής» των A/B και των C–G είναι επομένως σε διαφορετική σειρά και δεν συγκρίνονται.
  - Ο ισχυρισμός «provably disjoint by construction» του `PROVENANCE.md` δεν ισχύει όπως διατυπώνεται.
  - Εμπειρικά δεν βρέθηκε επικάλυψη. Καμία εγγραφή των A/B δεν καλύπτεται πάνω από 31.2% από έγγραφο των C–G, και ό,τι κοινό υπάρχει είναι boilerplate ή template κείμενο (§7).
- **Κοινά 13-grams:** η επικάλυψη μεταξύ όλων των Pile pools είναι 0.15–0.35% των 13-grams ενός pool. Οφείλεται σχεδόν αποκλειστικά σε κεφαλίδες αδειών (Apache/GPL/BSD/MIT) και σε templates. Το ίδιο επίπεδο εμφανίζεται και μεταξύ των C/D/E/G_pile, που είναι disjoint εκ κατασκευής, άρα είναι το «φυσικό» υπόβαθρο του Pile.

## 1. Σημείωση για τη μεταφορά των αρχείων

Στον πρώτο έλεγχο (≈21:05:50 τοπική ώρα) ο φάκελος περιείχε μόνο τα C/D/E και ένα **μισό** `F_openwebtext.jsonl`: 3 133 440 bytes, 2027 γραμμές, η τελευταία κομμένη. Η αντιγραφή ήταν ακόμη σε εξέλιξη.

Η τελευταία εγγραφή έγινε στις 21:06:25. Όλα τα αποτελέσματα παρακάτω είναι από τα πλήρη αρχεία, και τα sha256 έμειναν σταθερά σε όλους τους επόμενους ελέγχους.

## 2. SHA-256

| Pool | Γραμμές | sha256 (kuma_pools) | Αναφορά | Αποτέλεσμα |
|---|---|---|---|---|
| C_final | 3000 | `22937885eae14a9d…` | manifest `22937885eae14a9d…` | ✅ ταιριάζει |
| D_sel | 1500 | `55bb609161909391…` | manifest `55bb609161909391…` | ✅ (και R1: `55bb609161909391`) |
| E_sel | 1500 | `0d44ee08c16a9868…` | manifest `0d44ee08c16a9868…` | ✅ (και R1: `0d44ee08c16a9868`) |
| G_pile | 3000 | `85f8fad5ef43247c…` | manifest `85f8fad5ef43247c…` | ✅ ταιριάζει |
| F_openwebtext | 3000 | `510f59e8349315f2…` | manifest (history) `510f59e8349315f2…` | ✅ ταιριάζει |
| pool_A | 350 | `f252518f92f819ba983580f8e0de38de02da21167b22c4f296b55356627ad78a` | R1 `summary.json` `f252518f92f819ba…` | ✅ ακριβώς ίδιο |
| pool_B | 470 | `6147014e080668b6…` | PROVENANCE.md `6147014e080668b6…` | ✅ ταιριάζει |
| G_wikitext | 3000 | `ad7de3da82c1eb0b…` | PROVENANCE.md `ad7de3da82c1eb0b…` | ✅ ταιριάζει (δεν είναι στο manifest) |

Σχόλια:

- **Τα τοπικά αντίγραφα στο repo διαφέρουν μόνο σε CRLF.** Τα `ot_depth_runs/pools/pool_A.jsonl`, `pool_B.jsonl` και `G_wikitext.jsonl` έχουν διαφορετικό sha256 (π.χ. pool_A `95fe8d84…`) επειδή το `core.autocrlf=true` γράφει CRLF στο working copy. Αν αφαιρεθούν τα CR, είναι ίδια byte προς byte με τα αντίγραφα του cluster, και το blob στο git είναι `f252518f…`.
- **Το `manifest.json` δεν καλύπτει τα pool_A, pool_B και G_wikitext.** Η προέλευσή τους τεκμηριώνεται μόνο στο `PROVENANCE.md`.

## 3. Προέλευση και σειρά ροής

| Pool | Πηγή | Σειρά ροής | Θέσεις | Εργαλείο |
|---|---|---|---|---|
| pool_A (sel) | monology/pile-uncopyrighted, train | **shuffled** (seed 1234, buffer 10 000) | 200 blocks των 1024 GPT-2 tokens + padding 150 εγγράφων | `export_pools_jsonl.py` + `pad_pools.py` |
| pool_B (conf) | ίδια | **shuffled** (ίδια ροή) | 320 blocks + padding 150 εγγράφων | ίδια |
| C_final | ίδια | **unshuffled**, in order | [900, 3955) | `make_pools.py` |
| D_sel | ίδια | unshuffled | [3955, 5478) | `make_pools.py` |
| E_sel | ίδια | unshuffled | [5478, 7007) | `make_pools.py` |
| G_pile | ίδια | unshuffled | [7007, 10068) | `make_pools.py` |
| F_openwebtext | Skylion007/openwebtext, train | unshuffled | [0, 3000) | `make_pools.py` |
| G_wikitext | wikitext-103-raw-v1, train | unshuffled· ψευδο-έγγραφα ≈5000 χαρακτήρων από συνεχόμενες γραμμές | πρώτα 3000 | `make_wikitext_pool.py` |

Πηγές πληροφορίας:

- **C–G:** `manifest.json`.
- **Shuffle των A/B:** `otbli/otbli/data.py`, γρ. 31–32: `load_dataset(..., streaming=True)` και μετά `ds.shuffle(seed=seed, buffer_size=10_000)`. Από αυτή τη ροή διαβάζουν και το `export_pools_jsonl.py` (μέσω του cache `pools_gpt2-large_seed1234.pt`) και το `pad_pools.py` (καλεί απευθείας `_doc_stream(..., seed=1234)`).
- **Σειρά των C–G:** το `make_pools.py` διαβάζει `load_dataset(..., streaming=True)` χωρίς shuffle («Documents are consumed IN ORDER»).

**Ζεύγη με κοινή πηγή:**

| Ομάδα | Ζεύγη | Σχέση |
|---|---|---|
| Ίδιο dataset, **ίδια unshuffled ροή**, διαδοχικά διαστήματα | C×D, C×E, C×G_pile, D×E, D×G_pile, E×G_pile | Disjoint εκ κατασκευής (μη επικαλυπτόμενα `source_index` διαστήματα) |
| Ίδιο dataset, **ίδια shuffled ροή** | A×B | Υποτίθεται διαδοχικά, αλλά επικαλύπτονται κατά 2 έγγραφα λόγω σφάλματος (§5) |
| Ίδιο dataset, **shuffled vs unshuffled** | A×{C,D,E,G_pile}, B×{C,D,E,G_pile} | **Δεν** είναι disjoint εκ κατασκευής. Οι θέσεις 0–750 της shuffled ροής και 900+ της unshuffled δεν συγκρίνονται. Εμπειρικά δεν βρέθηκε επικάλυψη (§7) |
| Διαφορετικό dataset | κάθε ζεύγος με F_openwebtext ή G_wikitext (εκτός F×G_wikitext) | Disjoint εκ πηγής (εκτός από κείμενο που υπάρχει σε περισσότερα από ένα datasets) |
| Διαφορετικό dataset | F_openwebtext × G_wikitext | Disjoint εκ πηγής |

## 4. Επικάλυψη ανά ζεύγος (28 ζεύγη)

Μέθοδος:

- **(α) Κοινά έγγραφα:** sha256 του ακριβούς πεδίου `text` κάθε εγγραφής.
- **(β) Κοινά 13-grams:** σύνολα διακριτών 13-grams λέξεων, με λέξεις από `str.split()`.
- **Καμία κανονικοποίηση:** ούτε πεζά, ούτε αναίρεση της μορφοποίησης του WikiText.
- **«% του X»:** κοινά 13-grams / διακριτά 13-grams του X.
- **«Έγγρ. X»:** πόσα έγγραφα του X περιέχουν τουλάχιστον ένα κοινό 13-gram.

| Ζεύγος | Κοινά έγγρ. | Κοινά 13-grams | % του X | % του Y | Jaccard % | Έγγρ. X | Έγγρ. Y |
|---|---|---|---|---|---|---|---|
| pool_A × pool_B | **2** | 748 | 0.342 | 0.300 | 0.160 | 10/350 | 11/470 |
| pool_A × C_final | 0 | 443 | 0.202 | 0.020 | 0.018 | 14/350 | 42/3000 |
| pool_A × D_sel | 0 | 531 | 0.243 | 0.046 | 0.039 | 12/350 | 30/1500 |
| pool_A × E_sel | 0 | 403 | 0.184 | 0.036 | 0.030 | 10/350 | 24/1500 |
| pool_A × G_pile | 0 | 307 | 0.140 | 0.013 | 0.012 | 14/350 | 44/3000 |
| pool_A × F_openwebtext | 0 | 7 | 0.003 | 0.000 | 0.000 | 1/350 | 1/3000 |
| pool_A × G_wikitext | 0 | 0 | 0 | 0 | 0 | 0/350 | 0/3000 |
| pool_B × C_final | 0 | 543 | 0.217 | 0.024 | 0.022 | 18/470 | 54/3000 |
| pool_B × D_sel | 0 | 437 | 0.175 | 0.038 | 0.031 | 16/470 | 40/1500 |
| pool_B × E_sel | 0 | 378 | 0.151 | 0.033 | 0.027 | 18/470 | 39/1500 |
| pool_B × G_pile | 0 | 466 | 0.187 | 0.020 | 0.018 | 21/470 | 54/3000 |
| pool_B × F_openwebtext | 0 | 0 | 0 | 0 | 0 | 0/470 | 0/3000 |
| pool_B × G_wikitext | 0 | 0 | 0 | 0 | 0 | 0/470 | 0/3000 |
| C_final × D_sel | 0 | 1477 | 0.065 | 0.128 | 0.043 | 108/3000 | 76/1500 |
| C_final × E_sel | 0 | 1894 | 0.084 | 0.167 | 0.056 | 105/3000 | 71/1500 |
| C_final × G_pile | 0 | 2257 | 0.100 | 0.098 | 0.050 | 137/3000 | 135/3000 |
| C_final × F_openwebtext | 0 | 26 | 0.001 | 0.001 | 0.001 | 4/3000 | 9/3000 |
| C_final × G_wikitext | 0 | 14 | 0.001 | 0.001 | 0.000 | 3/3000 | 4/3000 |
| D_sel × E_sel | 0 | 1229 | 0.106 | 0.108 | 0.054 | 56/1500 | 54/1500 |
| D_sel × G_pile | 0 | 1261 | 0.109 | 0.055 | 0.037 | 74/1500 | 93/3000 |
| D_sel × F_openwebtext | 0 | 31 | 0.003 | 0.001 | 0.001 | 6/1500 | 12/3000 |
| D_sel × G_wikitext | 0 | 1 | 0.000 | 0.000 | 0.000 | 1/1500 | 2/3000 |
| E_sel × G_pile | 0 | 1761 | 0.155 | 0.077 | 0.051 | 62/1500 | 90/3000 |
| E_sel × F_openwebtext | 0 | 7 | 0.001 | 0.000 | 0.000 | 1/1500 | 1/3000 |
| E_sel × G_wikitext | 0 | 0 | 0 | 0 | 0 | 0/1500 | 0/3000 |
| G_pile × F_openwebtext | 0 | 61 | 0.003 | 0.003 | 0.001 | 5/3000 | 4/3000 |
| G_pile × G_wikitext | 0 | 0 | 0 | 0 | 0 | 0/3000 | 0/3000 |
| F_openwebtext × G_wikitext | 0 | 1 | 0.000 | 0.000 | 0.000 | 1/3000 | 1/3000 |

Μεγέθη (διακριτά 13-grams): pool_A 218 954 · pool_B 249 754 · C_final 2 261 832 · D_sel 1 157 317 · E_sel 1 133 304 · G_pile 2 298 675 · F_openwebtext 2 438 416 · G_wikitext 3 029 422.

Κανένα pool δεν έχει διπλότυπα εσωτερικά, και καμία γραμμή δεν απέτυχε στο parsing.

Για τα ζεύγη με το G_wikitext, η μέτρηση των 13-grams είναι εν μέρει τυφλή, γιατί δεν έγινε κανονικοποίηση. Το WikiText έχει `@-@` και κενά γύρω από τη στίξη, οπότε το ίδιο κείμενο σε μορφή Pile δεν θα έδινε τα ίδια 13-grams.

## 5. Κοινά έγγραφα: δείκτες

Οι δείκτες είναι 0-based, κατά σειρά γραμμών του jsonl.

| pool_A | pool_B | Λέξεις | Αρχή κειμένου |
|---|---|---|---|
| 348 | 320 | 296 | «Hormone Optimization — It is a fact that as we age, …» |
| 349 | 321 | 297 | «Reversible association of proteins into sub-visible amorphous aggregates …» |

Κανένα άλλο ζεύγος δεν έχει ούτε ένα κοινό έγγραφο.

**Αιτία (σχεδόν σίγουρα): σφάλμα στο `pad_pools.py`.**

- Τα A[0:200] και B[0:320] είναι τα decoded blocks από το cache (25×8 και 40×8 blocks των 1024 tokens).
- Τα A[200:350] και B[320:470] είναι το padding. Άρα τα κοινά έγγραφα είναι **τα 2 τελευταία έγγραφα του padding του A** και **τα 2 πρώτα του padding του B**.
- Η `stream_docs(source, skip, take, min_chars=200)` προσπερνά έγγραφα κάτω από 200 χαρακτήρες, αλλά τα μετρά στη θέση ροής `n`. Για να μαζέψει 150 έγγραφα, το padding του A κατανάλωσε επομένως 150 + k θέσεις.
- Η `main()` όμως ξεκινά το B από `start + extra_a`, δηλαδή υποθέτει ακριβώς 150 θέσεις. Έτσι τα πρώτα k έγγραφα του B είναι τα τελευταία k του A. Εδώ k = 2: υπήρχαν δύο σύντομα έγγραφα στις θέσεις [450, 600).
- Για τον ίδιο λόγο, το μήνυμα `stream positions [start, start + extra_a)` που τυπώνει το script, και που αντέγραψε το `PROVENANCE.md` ως [450, 600) και [600, 750), δεν είναι ακριβές.

**Συνέπεια:** 2 από τα 470 έγγραφα του confirmation pool (B) υπάρχουν και στο selection pool (A). Αυτό παραβιάζει τη disjointness selection/confirmation για τα runs που χρησιμοποιούν τα padded A/B: E2, E4 και το E5 `poolA` (για το E5 μόνο το A). Τα 2 έγγραφα είναι 2/470 εγγραφές και 593 από τις 258 942 λέξεις του B (≈0.23%). Δεν περιμένω να αλλάξει κανένα verdict (όλα είναι γ*=0), αλλά πρέπει να καταγραφεί (βλ. `PROVENANCE.md`, §2). Το `PROVENANCE.md` γράφει ότι «Both extensions were verified duplicate-free», που δεν ισχύει **μεταξύ** των δύο επεκτάσεων.

## 6. Σχεδόν-διπλότυπα (13-grams)

Ως «σχεδόν-διπλότυπο» μετρά κάθε ζεύγος εγγράφων όπου τα κοινά 13-grams καλύπτουν τουλάχιστον 50% των 13-grams ενός από τα δύο έγγραφα.

| Ζεύγος pools | Ζεύγη εγγράφων ≥50% |
|---|---|
| pool_A × pool_B | 2 (τα ακριβή διπλότυπα της §5) |
| pool_A × C_final / D_sel / E_sel / G_pile | 1 / 4 / 1 / 2 |
| pool_B × C_final / D_sel / G_pile | 2 / 2 / 4 |
| pool_B × E_sel | 0 |
| C_final × D_sel / E_sel / G_pile | 23 / 13 / 27 |
| D_sel × E_sel / G_pile | 14 / 33 |
| E_sel × G_pile | 15 |
| Οτιδήποτε × F_openwebtext ή G_wikitext | 0 |
| **Σύνολο** | **143** |

Σχεδόν όλα τα 143 είναι σύντομα αρχεία κώδικα όπου η κεφαλίδα της άδειας είναι το μεγαλύτερο μέρος του εγγράφου: Apache 2.0, GPL+Classpath (Oracle), BSD, MIT, Kubernetes/JetBrains/Liferay κ.ά.

Τα ζεύγη με κάλυψη ≥90% (εκτός από τα ακριβή της §5):

| Ζεύγος | Κάλυψη X / Y | Λέξεις X / Y | Περιεχόμενο |
|---|---|---|---|
| C_final[110] × G_pile[2301] | 91.7% / 91.4% | 290 / 291 | «OUTLOOK EMAIL NOTIFICATION — Your Date of Migration…»: το ίδιο template email, διαφέρει σε κενά και λίγα πεδία |
| C_final[2338] × E_sel[923] | 92.8% / 59.2% | 193 / 296 | Κεφαλίδα άδειας MIT (Sun / Urho3D) |
| D_sel[1025] × E_sel[310] | 75.0% / 96.8% | 52 / 43 | Τυποποιημένο κείμενο εκδότη («This article has been accepted for publication…», «contributed equally») |

Αυτά υπάρχουν ήδη μέσα στο Pile και δεν είναι σφάλμα κατασκευής. Τα C/D/E/G_pile είναι disjoint κατά θέση ροής, αλλά το Pile περιέχει σχεδόν πανομοιότυπα έγγραφα σε διαφορετικές θέσεις. Το ζεύγος C_final[110] × G_pile[2301] είναι το μόνο «πραγματικό» σχεδόν-διπλότυπο έγγραφο που δεν είναι boilerplate άδειας.

## 7. A/B απέναντι στα C–G: disjoint ή όχι;

**Εκ κατασκευής: όχι εγγυημένα.**

- Το `PROVENANCE.md` (§1–3) υποστηρίζει ότι τα C/D/E/G είναι «provably disjoint» από τα A/B επειδή ξεκινούν από τη θέση 900, ενώ τα A/B κατανάλωσαν θέσεις μικρότερες από 750.
- Όμως οι θέσεις των A/B είναι θέσεις της **shuffled** ροής (`_doc_stream`, buffer 10 000), ενώ το `make_pools.py` προσπερνά 900 έγγραφα της **unshuffled** ροής.
- Με buffer 10 000, κάθε ένα από τα πρώτα ~750 έγγραφα της shuffled ροής μπορεί να προέρχεται από τις πρώτες ~10 750 θέσεις της αρχικής σειράς. Αυτό καλύπτει όλο το [900, 10068) των C–G, εφόσον το shuffle κρατά την ίδια σειρά shards.
- Το `IterableDataset.shuffle` αναδιατάσσει και τη σειρά των shards, οπότε η shuffled ροή πιθανότατα ξεκινά από άλλο shard. Αυτό όμως είναι εικασία που δεν έχω ελέγξει, όχι απόδειξη.
- Το `SKIP_DOCS=900` (2× τα 450 που μέτρησε η `count_docs_consumed`) μετρά λοιπόν το σωστό πλήθος εγγράφων, αλλά σε άλλη σειρά.

**Εμπειρικά: δεν βρέθηκε επικάλυψη.**

- Ακριβή κοινά έγγραφα A/B × C–G: 0. Αυτό ελέγχει μόνο το padding (A[200:350], B[320:470]), γιατί τα υπόλοιπα είναι blocks με άλλα όρια.
- Τα blocks όμως ελέγχονται μέσω των 13-grams. Αν ένα block των 1024 tokens είχε κοπεί από έγγραφο των C–G, θα καλυπτόταν σχεδόν 100%. Υπολόγισα, για κάθε εγγραφή των A/B, τη μέγιστη κάλυψη από ένα μόνο έγγραφο των C–G:
  - pool_A: μέγιστο **29.7%** (A[190] από D_sel[481]: κεφαλίδα GPL+Classpath της Oracle).
  - pool_B: μέγιστο **31.2%** (B[442] από E_sel[51]). Είναι δύο διαφορετικά stubs της Wikipedia, ένα για κάθε είδος σκαθαριού (Monoxenus teocchii / Egesina anterufipennis), με το ίδιο template «is a species of beetle in the family Cerambycidae. It was described by Stephan von Breuning in …», 28 λέξεις το καθένα.
- Όλα τα κοινά 13-grams A/B × C–G είναι boilerplate αδειών ή template κείμενο, το ίδιο που μοιράζονται και τα C/D/E/G_pile μεταξύ τους.
- Οι λόγοι επικάλυψης A/B × C–G (0.14–0.24% του A/B) είναι στο ίδιο επίπεδο με τους λόγους C–G × C–G (0.07–0.17%), όπου η disjointness είναι εγγυημένη.

**Συμπέρασμα:** η disjointness A/B ↔ C–G στηρίζεται σε εμπειρικό έλεγχο, όχι σε κατασκευή. Η διατύπωση στο `PROVENANCE.md` (και όπου τη χρησιμοποιεί το paper, π.χ. Appendix «Pool provenance») πρέπει να διορθωθεί αναλόγως.

## 8. Ασυμφωνίες με το `PROVENANCE.md`

| Σημείο | PROVENANCE.md | Εύρημα |
|---|---|---|
| §2 padding | «Both extensions were verified duplicate-free» | 2 κοινά έγγραφα μεταξύ των επεκτάσεων A και B (§5) |
| §2 θέσεις | A: [450, 600), B: [600, 750), επόμενη ελεύθερη 750 | Το A κατανάλωσε ≥152 θέσεις· το B ξεκίνησε στη 600, μέσα στο εύρος του A |
| §1–3 disjointness | «provably disjoint by construction» από τα C/D/E/G | Οι θέσεις αφορούν διαφορετικές σειρές (shuffled vs unshuffled)· disjoint μόνο εμπειρικά (§7) |
| §1 ορολογία | pool_A «200 docs», pool_B «320 docs» | Είναι 200/320 **blocks** των 1024 GPT-2 tokens, decoded· τα όριά τους δεν συμπίπτουν με όρια εγγράφων |

## 9. Αναπαραγωγή

Τα scripts είναι στο scratchpad της συνεδρίας, που μπορεί να καθαριστεί:

- `C:\Users\nikit\AppData\Local\Temp\claude\6c0ddfc5a6af0df9\0efdb9cd-ae5e-4001-a05e-fd287cbf0812\scratchpad\overlap2.py`: πίνακας της §4 και δείκτες ζευγών.
- `C:\Users\nikit\AppData\Local\Temp\claude\6c0ddfc5a6af0df9\0efdb9cd-ae5e-4001-a05e-fd287cbf0812\scratchpad\near.py`: σχεδόν-διπλότυπα ≥50% (§6).
- `C:\Users\nikit\AppData\Local\Temp\claude\6c0ddfc5a6af0df9\0efdb9cd-ae5e-4001-a05e-fd287cbf0812\scratchpad\maxcov.py`: μέγιστη κάλυψη εγγραφών A/B από ένα έγγραφο C–G (§7).
- Πλήρεις έξοδοι: `overlap3_out.txt` και `near_out.txt` στον ίδιο φάκελο.

Εκτέλεση (μόνο ανάγνωση των pools):

```
python -I -X utf8 overlap2.py kuma_pools/{pool_A,pool_B,C_final,D_sel,E_sel,G_pile,F_openwebtext,G_wikitext}.jsonl
```

Αν θέλεις να κρατηθούν μόνιμα, μπορώ να τα αντιγράψω στο repo (π.χ. `ot_depth_runs/review/r7/`).
