# Metrics & statistics

Track many at once; do **not** collapse to a single "best" number. Each metric below names the hypothesis it serves.

## Per-cell metrics (A = note-author, B = query-author)

For each fact *f*, run B's query for *f* against A's corpus (A's notes + fixed distractor pool) via the fixed embedder:

- **HIT@k**, k ∈ {1, 4, 6, 10} — 1 if A's note for *f* is in the top k, else 0. (k=6 kept because it is the memory system's operating point.)
- **MRR** — mean reciprocal rank of A's note for *f*; rewards ranking it higher, more sensitive than HIT at the tight end.

A cell's score is the mean over facts. But **the fact-level 0/1 outcomes are the real data** — aggregation happens in the statistics, not before them.

## Aggregate metrics

| Metric | Serves | Notes |
|--------|--------|-------|
| **Diagonal gap** = mean(HIT@k \| A=B) − mean(HIT@k \| A≠B), per k | **H1 (primary)** | paired within fact; bootstrap CI over facts |
| **N×N heatmap** of HIT@k and MRR (+ human query row) | descriptive | the shape of the matrix is itself the picture |
| **Spearman ρ(shape-distance, HIT@k)** across pairs | H1 support | **secondary/exploratory** — too few author points to headline |
| **Migration drop (pp)** at fixed query side | **H2** | same-content note, native vs foreign author |
| **Decomposition deltas** — gap after each normalization rung | decomposition | which surface feature carries the effect |
| **Shape-vs-facet survival** — gap after facet-preserving reshaping | illusion test | survives → facet; collapses → shape |

## The unit of analysis is the fact, not the cell

This is the easiest place to fool yourself. With only 4–5 authors, treating each (A,B) *cell* as an independent data point badly overstates certainty — cells sharing an author are correlated. So:

- **Resample facts** for all bootstrap CIs (1,000+ resamples). Facts are the independent, replicable units.
- The same-vs-cross contrast is **paired within fact** (same fact seen by same-author and cross-author queries).
- Where a single model is wanted, a **mixed-effects logistic** on the fact-level HITs — outcome HIT, fixed effect = same-author indicator (and, secondarily, shape-distance), random intercepts for note-author, query-author, and fact — is the honest summary. Report it alongside the bootstrap, not instead of.

## Power / detectability (do this before scaling, Phase 2→3)

HIT@1 is a noisy binary and the effect under test is a *residual* the embedder was trained to suppress — so it may be small. Before committing to K, estimate the minimum detectable diagonal gap at the planned K and author count, and record it. If K is too small to detect a plausibly-small effect, either raise K or state the detectability ceiling up front. A null under an underpowered design is not evidence of absence, and we won't present it as one.

## Reporting rules (anti-self-deception)

- Report **all** preregistered ranks and both metrics; no quiet dropping of the ones that came out flat.
- Report the content-fidelity **drop rate** per author.
- Report CIs on everything headline; a gap without a CI is not reported.
- If robustness (second embedder / second shape axis) disagrees with the primary, say so — the disagreement is a finding, not a blemish to sand off.
