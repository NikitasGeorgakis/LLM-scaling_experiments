#!/usr/bin/env python3
"""R9, item 4: composition of the evaluated tokens of each pool, per tokenizer.

usage: python3 -I pool_tokens_facts.py <runs/r9/pool_tokens/pool_tokens.json> \
           <review/r9/pool_doc_subsets.json> [<out.json>]

Prints, per pool and tokenizer, the tokens a screen evaluates split by Pile
subset (the columns of the paper's composition table), the number of
documents behind them and how concentrated they are; checks that the labels
were reproduced exactly; and checks the GPT-2 row of pool A against the
paper's table (records 0-199 by tokens), which was computed independently
(review/r4b_r1b/, pools_heldout/components.json).
"""
import json
import sys

COLS = [("CC", ["Pile-CC"]), ("PubMed", ["PubMed Abstracts"]), ("SE", ["StackExchange"]),
        ("GitHub", ["Github"]), ("Wiki", ["Wikipedia (en)"]), ("USPTO", ["USPTO Backgrounds"]),
        ("PMC", ["PubMed Central"]), ("Law", ["FreeLaw"]), ("arXiv", ["ArXiv"]),
        ("DMM", ["DM Mathematics"])]
NAMED = {s for _, ss in COLS for s in ss}
# the paper's table (percent): pool A records 0-199 by tokens, and whole pools by documents
PAPER_A_TOKENS = [21.1, 3.2, 10.1, 24.6, 2.4, 4.9, 5.9, 14.9, 7.6, 5.1, 0.3]
PAPER_A_DOCS_N = 176
PAPER_DOCS = {"C_final": [30.8, 17.7, 17.0, 8.5, 8.7, 6.0, 3.3, 2.6, 1.3, 1.2, 2.9],
              "D_sel": [32.7, 15.9, 16.1, 9.7, 8.3, 6.3, 3.7, 2.5, 0.6, 1.6, 2.5],
              "E_sel": [28.9, 17.7, 17.9, 9.9, 9.6, 6.4, 2.3, 2.5, 1.0, 1.0, 2.7],
              "H_sel": [32.3, 16.4, 15.3, 9.9, 8.9, 6.3, 3.1, 2.5, 1.7, 1.1, 2.5]}


def to_cols(shares):
    row = [100 * sum(shares.get(s, 0.0) for s in ss) for _, ss in COLS]
    row.append(100 * sum(v for k, v in shares.items() if k not in NAMED))
    return row


def main():
    P = json.load(open(sys.argv[1]))
    L = json.load(open(sys.argv[2]))
    out_path = sys.argv[3] if len(sys.argv) > 3 else None
    ok = True

    print("labels:")
    for name, p in L.get("pools", {}).items():
        print(f"  {name:8s} documents={len(p['subsets'])} reproduced={p['reproduced']}")
        ok &= bool(p["reproduced"])
    if "pool_A" in L:
        print(f"  pool_A   {L['pool_A']['matched']} of {L['pool_A']['records']} records")

    head = "".join(f"{c:>7}" for c, _ in COLS) + f"{'other':>7}"
    print(f"\n{'pool':8s} {'tok':6s} {'tokens':>8} {'docs':>5} {'eff':>6} {'top1':>6} "
          f"{'top5':>6} {'top10':>6} {'b.med':>6} {'b>50%':>5} |{head}")
    rows = []
    for r in P["results"]:
        tc = to_cols(r["subset_share_tokens"])
        dc = to_cols(r["subset_share_documents"])
        has_pile = any(k in NAMED for k in r["subset_share_tokens"])
        row = {"pool": r["pool"], "tokenizer": r["tokenizer"], "tokens": r["tokens"],
               "lines_used": r["lines_used"], "documents": r["documents"],
               "effective_documents": r["effective_documents"],
               "share_top1": r["share_top1"], "share_top5": r["share_top5"],
               "share_top10": r["share_top10"],
               "batch_max_doc_share_median": r["batch_max_doc_share_median"],
               "batches_one_doc_over_half": r["batches_one_doc_over_half"],
               "approximate": r["approximate_attribution"],
               "tokens_pct": tc if has_pile else None,
               "documents_pct": dc if has_pile else None,
               "top_documents": r["top_documents"][:5]}
        rows.append(row)
        cols = "".join(f"{x:7.1f}" for x in tc) if has_pile else "   (no Pile subsets)"
        print(f"{r['pool']:8s} {r['tokenizer']:6s} {r['tokens']:>8} {r['documents']:>5} "
              f"{r['effective_documents']:>6.1f} {100 * r['share_top1']:>5.1f}% "
              f"{100 * r['share_top5']:>5.1f}% {100 * r['share_top10']:>5.1f}% "
              f"{100 * r['batch_max_doc_share_median']:>5.1f}% "
              f"{r['batches_one_doc_over_half']:>5} |{cols}"
              f"{'  approx.' if r['approximate_attribution'] else ''}")

    # ---- check against the paper's table ----------------------------------------
    a = [x for x in rows if x["pool"] == "pool_A" and x["tokenizer"] == "gpt2"]
    if a:
        got = [round(x, 1) for x in a[0]["tokens_pct"]]
        # the paper's row was computed from the original 1024-token blocks
        # (review/r4b/components_pool_A.json); this one follows pack_pool's
        # accounting (re-tokenized records plus separators): agreement to
        # within rounding (0.05) plus 0.02 percentage points is expected
        dev = max(abs(x - p) for x, p in zip(a[0]["tokens_pct"], PAPER_A_TOKENS))
        same = dev <= 0.07
        print(f"\npool A, GPT-2, by tokens: {got}\n  paper table:             {PAPER_A_TOKENS}"
              f" -> max deviation {dev:.3f} pp, {'agrees' if same else 'DIFFERENT'};"
              f" documents {a[0]['documents']}"
              f" (paper {PAPER_A_DOCS_N})")
        ok &= same and a[0]["documents"] == PAPER_A_DOCS_N
    print("\nevaluated tokens against whole-pool documents (percentage points, largest gaps):")
    for x in rows:
        if x["pool"] in PAPER_DOCS and x["tokens_pct"]:
            gaps = sorted(((t - p, c) for t, p, c in zip(x["tokens_pct"], PAPER_DOCS[x["pool"]],
                                                         [c for c, _ in COLS] + ["other"])),
                          key=lambda z: -abs(z[0]))[:3]
            print(f"  {x['pool']:8s} {x['tokenizer']:6s} " +
                  ", ".join(f"{c} {g:+.1f}" for g, c in gaps))
    if out_path:
        json.dump({"columns": [c for c, _ in COLS] + ["other"], "rows": rows,
                   "labels_ok": ok}, open(out_path, "w"), indent=1)
        print(f"\n-> {out_path}")
    print("\nRESULT:", "LABELS REPRODUCED AND POOL A MATCHES THE PAPER" if ok else
          "CHECK THE ITEMS ABOVE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
