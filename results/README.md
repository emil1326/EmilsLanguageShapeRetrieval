# results/

Metrics and figures — tracked in git. Empty until Phase 4. Planned contents:

- `matrix/` — the N×N HIT@k / MRR cells (+ human query row), per embedder.
- `heatmap.*` — the diagonal-vs-off-diagonal picture; the shape of the matrix is itself a result.
- `diagonal_gap.json` — the primary estimand: same-vs-cross HIT gap per rank, with fact-level bootstrap CIs.
- `decomposition.*` — gap remaining after each normalization rung (Phase 5).
- `shape_vs_facet.json` — reshaping-test survival/collapse (Phase 6).
- `migration.json` — H2 drop (pp) + second-embedder / second-axis robustness (Phase 7).
- `shape-cards/` — one card per model: function-word fingerprint, sentence-length distribution, punctuation rates, hedging tics, structural habits, with real note/query examples (Phase 8).

Numbers here are the source; [`../paper/PAPER.md`](../paper/PAPER.md) is the narration. Anything headline carries a CI.
