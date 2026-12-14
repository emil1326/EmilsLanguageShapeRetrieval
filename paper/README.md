# paper/

| File | What it is | HTML report |
|---|---|---|
| [`PAPER_final.md`](PAPER_final.md) | The reference version (v2.0, December 2026). Start here. | |
| [`PAPER.md`](PAPER.md) | First full draft, July 2026 | [`../results/report.html`](../results/report.html) |
| [`PAPER_clean.md`](PAPER_clean.md) | Second draft, rewritten from the raw data | [`../results/report_clean.html`](../results/report_clean.html) |
| [`PAPER_bare.md`](PAPER_bare.md) | Third draft, findings only, from the ledgers | [`../results/report_bare.html`](../results/report_bare.html) |

The three drafts are kept exactly as they were. Where they disagree with the final version, the final version is right: its Appendix B lists every change and the reason.

## Reading the drafts today

Two things have changed around them.

**The MS MARCO texts are no longer in the repository.** The drafts describe a fully committed corpus. The 150 passages are now referenced by identifier, so run `python scripts/fetch_msmarco.py` once before any analysis of dataset #0. The notes, queries and judgments are still committed. See [`../corpus/README.md`](../corpus/README.md).

**Commit hashes changed in December 2026**, when those texts were taken out of the git history. The drafts, the ledgers (`git` field) and `results/reconciliation.md` cite the old ones:

| Cited | Same commit today |
|---|---|
| `33b3bdb` | `9f3ad6f` |
| `af5095d` | `55d1639` |
| `931f643` | `846ab61` |
| `a8e55c6` | `a14d5e5` |

Apart from the MS MARCO files, these commits have the same content, date and message as before.
