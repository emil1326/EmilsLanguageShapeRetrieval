# 0001 — Architecture & re-centering on the diagonal

**Date:** 2026-07-02
**Status:** accepted (pre-data)

## Context

The brief in [`../../EXPERIMENT.md`](../../EXPERIMENT.md) frames the study as a confirmatory correlation between shape-distance and retrieval success, with author-model *migration* (H2) as the "money result." But the project's actual origin is narrower and more exploratory: the observation that a model retrieves *its own* notes better than another model retrieves the same notes, and the wish to not just measure that but to *see the shape* and understand *why*. Those two framings weight the work differently.

## Decisions

1. **The diagonal is the primary estimand, not ρ.** The headline is the same-author vs cross-author HIT gap (paired, fact-level, bootstrap CI over facts). With only 4–5 authors, a Spearman ρ across pairs has too few independent points to carry a conclusion, so it is explicitly demoted to secondary/exploratory. This matches the origin question ("does a model retrieve itself better") rather than the brief's correlation framing.

2. **Two new first-class arms serve the "why" and the "illusion":** a *decomposition* normalization ladder (what surface features carry the effect) and a *shape-vs-facet* reshaping test (surface shape vs same-mind angle re-selection). Neither is in the brief; both are what Emil actually asked to see.

3. **Front-load the two study-killing risks.** Phase 1 tests whether content can be held fixed at all; Phase 2 calibrates distractor hardness so the task isn't at ceiling. Most cost happens only after both pass. Rationale: an autonomous run that scales first and checks later can burn the whole budget producing an uninterpretable or ceilinged matrix.

4. **Stylometry is the a-priori primary shape axis.** Cheap and genuinely independent of the retrieval embedder (avoids a partly-definitional correlation). Nomic-centroid is secondary; cross-perplexity is optional and may be dropped (Ollama logprob reliability).

5. **The corpus is a committed, versioned artifact.** Ollama is not bit-deterministic even at temperature 0, so reproducibility is anchored to the *data*, not to re-running generation. `.gitignore` excludes weights/venv but tracks `corpus/` and `results/`.

6. **Content-fidelity is checked per-item against the skeleton,** by a non-author model, with the drop rate reported. More defensible than pairwise A-vs-B equivalence and partly sidesteps the judge-family collision.

7. **Drop the training-seed shape axis.** We have a within-family *size* pair (Qwen 4B/9B) but no seed-siblings exist for these models, so §5's seed claim isn't testable here. Said plainly rather than faked.

## Resolved by Emil

- **Use the Claude version stack as the primary author set (2026-07-02).** Not just one Claude cell — the whole ladder (Opus 4.5 → 4.6 → 4.7 → 4.8, Sonnet 4.6 → 5, Haiku 4.5), with the local models kept as cross-family contrast. Rationale: the observation is about Claude, and a *within-family version ladder* is the cleanest H2/migration axis there is — "notes written by Opus 4.5, queried by Opus 4.8" is literally the base-model-upgrade scenario Mira faces. Consequence: the fidelity judge must be a genuinely third-party model (outside Claude **and** the local authors). See [`../../design/preregistration.md`](../../design/preregistration.md) §1, §7.

## Still deferred to Emil (see [`../../design/preregistration.md`](../../design/preregistration.md) §Open)

- **Anthropic API key + roster scope** (full ~9-model Claude set vs the 3-author MVP slice first).
- **Fidelity judge vendor** (GPT/Gemini vs a held-out local).
- The final **public repo name** (`AiLangShapeInRetreival` misspells "Retrieval").

## Consequences

- If Phase 4 shows no diagonal, Phases 5–6 shift from "explain the effect" to "confirm the null and understand why the pilot suggested one."
- Mirrors the sibling repo [`EmilsRecallIndexModelTest`] conventions: CC BY-NC 4.0, `CITATION.cff`, `paper/PAPER.md`, `scripts/`, committed synthetic corpus, paired-bootstrap rigor.
