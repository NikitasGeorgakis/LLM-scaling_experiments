#!/usr/bin/env python3
"""Write the paper's two appendix subsections for R9 items 3 and 4 (LaTeX),
with every number taken from the analysis outputs.

usage: python3 -I make_r9_34_sections.py <r1b_kl_facts.json> <pool_tokens_facts.json> \
           <pool_tokens.json> <pool_doc_subsets.json> <components_pool_A.json> \
           <out.tex> [<numbers.json>]

<components_pool_A.json> is review/r4b/components_pool_A.json (inside
review/r4b_r1b/r4b_r1b_results.tgz): the earlier, independent count of pool
A's tokens by Pile subset behind the paper's composition table.
"""
import json
import math
import sys

KF = json.load(open(sys.argv[1]))["facts"]
PT = json.load(open(sys.argv[2]))
PF = json.load(open(sys.argv[3]))
LA = json.load(open(sys.argv[4]))
OLD_A = json.load(open(sys.argv[5]))["records_0_199"]["by_tokens_share"]
OUT = sys.argv[6]
NUMS_OUT = sys.argv[7] if len(sys.argv) > 7 else None

# whole-pool document shares quoted from the paper's composition table (percent)
DOC_PCT = {("D_sel", "PubMed Central"): 3.7, ("E_sel", "Github"): 9.9,
           ("C_final", "ArXiv"): 1.3}
ABBR = {"Pile-CC": "CC", "PubMed Abstracts": "PubMed", "StackExchange": "SE",
        "Github": "GitHub", "Wikipedia (en)": "Wiki", "USPTO Backgrounds": "USPTO",
        "PubMed Central": "PMC", "FreeLaw": "Law", "ArXiv": "arXiv",
        "DM Mathematics": "DMM", "Gutenberg (PG-19)": "PG-19"}
POOL = {"pool_A": "A", "C_final": "C", "D_sel": "D", "E_sel": "E", "H_sel": "$H$",
        "L_sel": "$L_{\\mathrm{sel}}$", "L_conf": "$L_{\\mathrm{conf}}$"}
TOKN = {"gpt2": "GPT-2", "pythia": "Pythia", "llama": "Llama-3.2"}
MRATE = round(json.load(open(sys.argv[1]))["constants"]["m_gpt2l"], 2)     # exchange rate for GPT-2 Large (Kaplan et al.)


def f(x, d):
    return f"{x:.{d}f}"


def sg(x, d):
    return ("+" if x >= 0 else "-") + f(abs(x), d)


# ------------------------------------------------------------------ item 3
A, C, D, E = KF["A_r1"], KF["C_r1b"], KF["D_r1"], KF["E_r1"]
CELLS = (("A", A), ("D", D), ("E", E), ("C", C))
for k, F in CELLS:
    assert F["integrity_ok"], k
S = {k: F["screen"] for k, F in CELLS}
nG, nA, nC = len(S["A"]["gammas"]), S["A"]["n_batches"], S["C"]["n_batches"]
Jmins = {k: S[k]["J_all_min"] for k in S}
Jmin_pool = min(Jmins, key=Jmins.get)
flips = S["D"]["feasibility_changes_at"]
assert all(not S[k]["feasibility_changes_at"] for k in ("A", "C", "E"))
assert all(D["rows"][f"{g}"]["feasible_all"] and not D["rows"][f"{g}"]["feasible_first"]
           for g in flips)
assert all(not S[k]["J_sign_changes_at"] for k in S)
Jflip = min(D["rows"][f"{g}"]["J_all"] for g in flips)
share_small = max(S[k]["KL_share_small_gamma_max"] for k in S)
share_large = min(S[k]["KL_share_large_gamma_min"] for k in ("A", "D", "E"))
ret_first = [k for k in ("A", "D", "E", "C") if S[k]["break_even_first"] > MRATE]
ret_all = [k for k in ("A", "D", "E", "C") if S[k]["break_even_all"] > MRATE]
assert ret_first == ["A"] and ret_all == ["A", "D"], (ret_first, ret_all)
ci = {k: F["rows"][f"{S[k]['at_gamma_all']}"]["m_star_all_ci"] for k, F in CELLS}
assert [k for k in ci if ci[k][1] < MRATE] == ["E"]
klr = {k: S[k]["KL_ratio_range"] for k in S}
klr_txt = {"A": f"{klr['A'][0]:.1f}--{klr['A'][1]:.1f}", "C": f"{klr['C'][0]:.1f}",
           "E": f"{klr['E'][0]:.1f}--{klr['E'][1]:.1f}",
           "D": f"{klr['D'][0]:.2f}--{klr['D'][1]:.2f}"}
rep = {k: f(S[k]["rep_ratio_range"][0], 2) for k in S}
m1 = {k: f(S[k]["break_even_first"], 3 if k == "E" else 2) for k in S}
ma = {k: f(S[k]["break_even_all"], 3 if k == "E" else 2) for k in S}
kl_lo, kl_hi = min(v[0] for v in klr.values()), max(v[1] for v in klr.values())

rows3 = []
for k, F, lab in (("A", A, "A"), ("D", D, "D"), ("E", E, "E"), ("C", C, "C")):
    s = S[k]
    R = F["rows"][f"{s['at_gamma_all']}"]
    lo, hi = R["m_star_all_ci"]
    rows3.append(f"{lab} & {s['n_batches']} & {f(s['L0'], 3)} & {f(s['break_even_first'], 3)} "
                 f"({s['at_gamma_first']:g}) & {f(s['break_even_all'], 3)} ({s['at_gamma_all']:g}) & "
                 f"$[{sg(lo, 2) if lo < 0 else f(lo, 2)},\\,{f(hi, 2)}]$ & "
                 f"{f(R['KL_ratio_mean_first'], 2)} & ${sg(s['J_all_min'], 4)}$ \\\\")

flip_txt = "$, $".join(f"{g:g}" for g in flips)
sec3 = rf"""\subsection{{KL and $\Drep$ on every batch}}\label{{sec:allbatch}}

\qa{{The screens estimate KL and $\Drep$ on the first batch of a pool. Would
the verdict of the cell nearest break-even change with estimates on every
batch?}}{{No: $J$ stays positive at every gate on every pool. The estimate of
KL on one batch is noisy (over every batch KL is ${kl_lo:.2f}$ to ${kl_hi:.0f}$ times as
large), which moves the break-even price of that cell, not its verdict.}}

\paragraph{{Design.}} This exploratory check re-evaluates the closest cell,
\texttt{{copy\_next}} at position~34 of GPT-2 Large, with KL and $\Drep$ on
every batch: on pool~C at the gate fixed in advance ($\gamma=0.1$, {nC}
batches) and on pools A, D and E at the {nG} gates of its full-grid screens
({nA} batches). The per-batch losses equal those of the evaluation on pool~C
and of those screens (largest difference~0), the first-batch
KL and $\Drep$ equal the stored values, and the rebuilt candidate is
identical to the locked one.

\paragraph{{One batch is a noisy estimate.}} Averaged over all batches, KL
is {klr_txt['A']} times its first-batch value on pool~A, {klr_txt['C']} times on
C, {klr_txt['E']} times on E and {klr_txt['D']} times on D, whose first batch
is atypical; for $\Drep$ the factors are {rep['A']}, {rep['C']}, {rep['E']} and
{rep['D']}.

\paragraph{{No verdict changes at the pre-specified price.}} With both
measured on every batch, $J>0$ at every gate on every pool (smallest
${sg(Jmins[Jmin_pool], 4)}$, pool~{Jmin_pool}). Feasibility changes only on
pool~D, at $\gamma={flip_txt}$, from infeasible to feasible, where
$J\ge{sg(Jflip, 3)}$. At $\gamma\le0.1$ the KL term is at most
{math.ceil(100 * share_small):d}\% of the penalty terms of $J$, at $\gamma\ge0.5$ at
least {math.floor(100 * share_large):d}\%.

\paragraph{{The break-even multipliers move}} (Table~\ref{{tab:allbatch}}):
from {m1['A']} to {ma['A']} on pool~A, from {m1['D']} to {ma['D']} on D, from
{m1['E']} to {ma['E']} on E, and from {m1['C']} to {ma['C']} out of sample. At the
exchange rate of Section~\ref{{sec:price}} for GPT-2 Large ($m={MRATE}$) the
copy would be retained on pools A and D, not on E or out of sample; the
intervals are wide, and only that of pool~E lies below ${MRATE}$.

\begin{{table}}[!htbp]
\caption{{KL and $\Drep$ on every batch: \texttt{{copy\_next}} at
position~34 of GPT-2 Large. $m^*$: break-even multiplier of
$\lambda_{{\mathrm{{eff}}}}$, the largest $(r-P)/c$ over the feasible gates with
$\dL<0$, where $J=P+c-r$ with $r$ the loss term, $c$ the efficiency term and
$P$ the other penalties; the gate in brackets. First batch: KL and $\Drep$ as
in the screens; all batches: averaged over every batch. CI$_{{95}}$:
percentile bootstrap over batches, all quantities resampled together
(10{{,}}000 resamples). KL ratio: all batches over first batch, at the gate of
the all-batch $m^*$. Smallest $J$: over all gates, all batches. Pool~C:
the gate fixed in advance only.}}\label{{tab:allbatch}}
\begin{{center}}\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}l r r l l l r r@{{}}}}
\toprule
Pool & Batches & $L_0$ & $m^*$, first batch & $m^*$, all batches & CI$_{{95}}$ & KL ratio & Smallest $J$ \\
\midrule
{chr(10).join(rows3)}
\bottomrule
\end{{tabular}}
\end{{center}}
\end{{table}}
"""

# ------------------------------------------------------------------ item 4
assert PT["labels_ok"], "labels not reproduced exactly"
FR = {(r["pool"], r["tokenizer"]): r for r in PT["rows"]}
FULL = {(r["pool"], r["tokenizer"]): r for r in PF["results"]}
cols = PT["columns"]


def tokpct(key, subset):
    return FR[key]["tokens_pct"][cols.index(ABBR[subset])]


def book(key):
    """Share of the largest Gutenberg document; it must be the whole PG-19 share."""
    t = [d for d in FULL[key]["top_documents"] if d["subset"] == "Gutenberg (PG-19)"]
    whole = FULL[key]["subset_share_tokens"].get("Gutenberg (PG-19)", 0.0)
    assert t and abs(t[0]["share"] - whole) < 1e-12, key
    return 100 * t[0]["share"]


pile = [r for r in PT["rows"] if r["tokens_pct"] is not None]
pile25 = [r for r in pile if r["tokens"] == 25 * 8192]
docs_lo, docs_hi = min(r["documents"] for r in pile), max(r["documents"] for r in pile)
eff_lo, eff_hi = (min(r["effective_documents"] for r in pile),
                  max(r["effective_documents"] for r in pile))
b_lo = min(r["batches_one_doc_over_half"] for r in pile25)
b_hi = max(r["batches_one_doc_over_half"] for r in pile25)
rc = FR[("C_final", "gpt2")]
L1, L2 = FR[("L_sel", "llama")], FR[("L_conf", "llama")]
nums4 = {"D_pmc": round(tokpct(("D_sel", "gpt2"), "PubMed Central")),
         "D_book": round(book(("D_sel", "gpt2"))),
         "H_book": [round(book(("H_sel", t))) for t in ("gpt2", "pythia", "llama")],
         "E_gh": round(tokpct(("E_sel", "gpt2"), "Github")),
         "C_ax": round(tokpct(("C_final", "gpt2"), "ArXiv"))}
new_a = FULL[("pool_A", "gpt2")]["subset_share_tokens"]
A_dev = max(abs(100 * new_a.get(k, 0) - 100 * OLD_A.get(k, 0)) for k in set(new_a) | set(OLD_A))
nd = {n: len(LA["pools"][n]["subsets"]) for n in ("C_final", "D_sel", "E_sel", "H_sel")}
assert all(LA["pools"][n]["reproduced"] for n in nd)
A_exact = sum(LA["pool_A"]["matched"].values())
assert A_exact == LA["pool_A"]["records"] and set(LA["pool_A"]["matched"]) <= {"exact", "exact_padding"}

order = [("pool_A", "gpt2"), ("pool_A", "pythia"), ("C_final", "gpt2"), ("D_sel", "gpt2"),
         ("D_sel", "pythia"), ("E_sel", "gpt2"), ("H_sel", "gpt2"), ("H_sel", "pythia"),
         ("H_sel", "llama"), ("L_sel", "llama"), ("L_conf", "llama")]
lines4 = []
for key in order:
    r, full = FR[key], FULL[key]
    nb = r["tokens"] // 8192
    if r["tokens_pct"] is not None:
        top3 = list(full["subset_share_tokens"].items())[:3]
        srcs = ", ".join(f"{ABBR.get(k, k)} {100 * v:.1f}" for k, v in top3)
    else:
        srcs = "FineWeb-Edu (no subsets)"
    star = "$^*$" if r["approximate"] else ""
    tok = f"{r['tokens']:,}".replace(",", "{,}")
    lines4.append(f"{POOL[key[0]]} & {TOKN[key[1]]}{star} & {tok} & {r['documents']} & "
                  f"{r['effective_documents']:.1f} & {100 * r['share_top1']:.1f} & "
                  f"{100 * r['share_top10']:.1f} & {r['batches_one_doc_over_half']}/{nb} & "
                  f"{srcs} \\\\")


def th(n):
    return f"{n:,}".replace(",", "{,}")


sec4 = rf"""\subsection{{The tokens that the screens evaluate}}\label{{sec:evaltokens}}

\qa{{Table~\ref{{tab:composition}} describes each pool by its documents. Is
that the text a screen evaluates?}}{{No. A screen reads only the first
$2.0\times10^{{5}}$ tokens of a pool, and in every Pile pool a few long
documents carry most of them. The Pythia comparison of
Section~\ref{{sec:depend}} between pools A, D and $H$ is therefore one between
three small samples of different text, not between pool~A and typical Pile
text, and the absence of gains on D and $H$ holds for these samples.}}

\paragraph{{Design.}} This exploratory check attributes every token that a
screen evaluates to its source document and Pile subset, per tokenizer,
following \texttt{{pack\_pool}} line by line. Subsets are recovered by
re-streaming each pool's source, reproduced exactly for pools C, D, E and
$H$ ({th(nd['C_final'])}, {th(nd['D_sel'])}, {th(nd['E_sel'])} and {th(nd['H_sel'])} documents), and for pool~A by
replaying its stream ({A_exact} of {LA['pool_A']['records']} records). Pool~A's GPT-2 shares agree with
Table~\ref{{tab:composition}} to within {A_dev:.2f} percentage points.

\paragraph{{A few documents carry each Pile pool}}
(Table~\ref{{tab:evaltokens}}). The evaluated tokens come from {docs_lo}--{docs_hi}
documents, with an effective number of {round(eff_lo)}--{round(eff_hi)}, and a single document is the
majority of {b_lo}--{b_hi} of the 25 batches ({rc['batches_one_doc_over_half']} of {rc['tokens'] // 8192} on pool~C). The FineWeb-Edu
pools of Llama-3.2-1B are far more diverse ({L1['documents']} and {L2['documents']} documents, effective {round(L1['effective_documents'])} and
{round(L2['effective_documents'])}).

\paragraph{{The evaluated text is not the pool's text by documents.}}
Pool~D, whose documents match $H$ by source, is by GPT-2 tokens {nums4['D_pmc']}\% PubMed
Central ({DOC_PCT[('D_sel', 'PubMed Central')]}\% of its documents) and {nums4['D_book']}\% one Gutenberg book; pool~$H$ is
{nums4['H_book'][0]}\% one Gutenberg book ({nums4['H_book'][1]}\% with Pythia's tokenizer, {nums4['H_book'][2]}\% with Llama's);
pool~E is {nums4['E_gh']}\% GitHub ({DOC_PCT[('E_sel', 'Github')]}\% of its documents) and pool~C {nums4['C_ax']}\% arXiv
({DOC_PCT[('C_final', 'ArXiv')]}\%). In pool~A, code and legal text are over-represented in the same way
(Table~\ref{{tab:composition}}).

\begin{{table}}[!htbp]
\caption{{The tokens that a screen evaluates on each pool: the first
$B\times8\times1024$ tokens of the pool file, by source document and Pile
subset. Effective: inverse of
the sum of squared document shares. Top~1, top~10: share of the largest
document and of the ten largest, in percent. Batches $>50\%$: batches in which
one document makes up more than half the tokens. Sources: the three largest
Pile subsets by tokens, in percent; PG-19: Gutenberg (PG-19); other
abbreviations as in Table~\ref{{tab:composition}}. $^*$Pool~A's records are
split between their source documents in proportion to GPT-2 tokens, which is
approximate for another tokenizer.}}\label{{tab:evaltokens}}
\begin{{center}}\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}l l r r r r r r l@{{}}}}
\toprule
Pool & Tokenizer & Tokens & Documents & Effective & Top 1 & Top 10 & Batches $>50\%$ & Sources \\
\midrule
{chr(10).join(lines4)}
\bottomrule
\end{{tabular}}
\end{{center}}
\end{{table}}
"""

open(OUT, "w").write(sec3 + "\n" + sec4)
nums = {"item3": {"n_gates": nG, "n_batches_A": nA, "n_batches_C": nC, "J_all_min": Jmins,
                  "J_all_min_pool": Jmin_pool, "feasibility_flips_D": flips,
                  "J_at_flips_min": Jflip, "KL_share_small_max": share_small,
                  "KL_share_large_min": share_large, "retained_first": ret_first,
                  "retained_all": ret_all, "m_star_all_ci": ci,
                  "KL_ratio_ranges": klr, "rep_ratios": {k: S[k]["rep_ratio_range"][0] for k in S},
                  "break_even": {k: [S[k]["break_even_first"], S[k]["break_even_all"]] for k in S},
                  "KL_ratio_all_range": [min(v[0] for v in klr.values()),
                                         max(v[1] for v in klr.values())]},
        "item4": dict(nums4, docs=[docs_lo, docs_hi], effective=[eff_lo, eff_hi],
                      batches_over_half=[b_lo, b_hi],
                      C_batches_over_half=[rc["batches_one_doc_over_half"], rc["tokens"] // 8192],
                      L=[L1["documents"], L2["documents"], L1["effective_documents"],
                         L2["effective_documents"]],
                      A_dev_pp=A_dev, label_docs=nd, A_records_exact=A_exact)}
if NUMS_OUT:
    json.dump(nums, open(NUMS_OUT, "w"), indent=1)
print(json.dumps(nums, indent=1))
print("->", OUT)
