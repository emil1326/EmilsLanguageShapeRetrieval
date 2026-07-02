# 0001 — Architecture & re-centering on the diagonal

**Date:** 2026-07-02
**Status:** accepted (pre-data)

## Context

The brief in [`../brief.md`](../brief.md) frames the study as a confirmatory correlation between shape-distance and retrieval success, with author-model *migration* (H2) as the "money result." But the project's actual origin is narrower and more exploratory: the observation that a model retrieves *its own* notes better than another model retrieves the same notes, and the wish to not just measure that but to *see the shape* and understand *why*. Those two framings weight the work differently.

## Decisions

1. **The diagonal is the primary estimand, not ρ.** The headline is the same-author vs cross-author HIT gap (paired, fact-level, bootstrap CI over facts). With so few authors (even the full ~13-model roster is thin for a pair-wise correlation), a Spearman ρ across pairs has too few independent points to carry a conclusion, so it is explicitly demoted to secondary/exploratory. This matches the origin question ("does a model retrieve itself better") rather than the brief's correlation framing.

2. **Two new first-class arms serve the "why" and the "illusion":** a *decomposition* normalization ladder (what surface features carry the effect) and a *shape-vs-facet* reshaping test (surface shape vs same-mind angle re-selection). Neither is in the brief; both are what Emil actually asked to see.

3. **Front-load the two study-killing risks.** Phase 1 tests whether content can be held fixed at all; Phase 2 calibrates distractor hardness so the task isn't at ceiling. Most cost happens only after both pass. Rationale: an autonomous run that scales first and checks later can burn the whole budget producing an uninterpretable or ceilinged matrix.

4. **Stylometry is the a-priori primary shape axis.** Cheap and genuinely independent of the retrieval embedder (avoids a partly-definitional correlation). Nomic-centroid is secondary; cross-perplexity is optional and may be dropped (Ollama logprob reliability).

5. **The corpus is a committed, versioned artifact.** Ollama is not bit-deterministic even at temperature 0, so reproducibility is anchored to the *data*, not to re-running generation. `.gitignore` excludes weights/venv but tracks `corpus/` and `results/`.

6. **Content-fidelity is checked per-item against the skeleton,** by a non-author model, with the drop rate reported. More defensible than pairwise A-vs-B equivalence and partly sidesteps the judge-family collision.

7. **Drop the training-seed shape axis.** We have a within-family *size* pair (Qwen 4B/9B) but no seed-siblings exist for these models, so §5's seed claim isn't testable here. Said plainly rather than faked.

8. **Right-size the migration axis (advisor pass).** Adjacent Claude versions are the *smallest* shape gap in the roster, and e5-small is paraphrase-invariant, so that is the lowest-signal region — the preliminary numbers put the signal at the wide contrast (human→Opus 0.45 vs Sonnet→Opus 0.07). The version ladder stays (it is the real-world-relevant scenario) but is no longer billed as the headline; the diagonal-vs-widest-contrast gap is. The **human query row moves into the Phase 2 pilot** to prove the instrument resolves the wide gap before betting on version gradients.

9. **Layout: keep the root to front-door essentials.** `EXPERIMENT.md → docs/brief.md`, `ROADMAP.md → docs/roadmap.md`. Root now holds only `README` / `LICENSE` / `CITATION` / `.gitignore` + working folders. `design/` = the frozen study contract; `docs/` = everything explanatory/planning. This intentionally diverges from the sibling repo (which keeps `EXPERIMENT.md` at root) per Emil's cleanup direction.

10. **Claude generation runs on Emil's subscription, not an API key.** Access modes: current tiers via a subagent `model` override (`opus`/`sonnet`/`haiku`/`fable`); specific/older versions via a session `/model` switch (Emil's action) with the batch generated as the switched-in version; a *possible* subagent version-pin is to be tested in Phase 1. The version ladder therefore stays in scope (contra an earlier over-correction that removed it). Consequences: no cost gate but a "small batches, save incrementally" operating rule; the fidelity judge must be a **held-out local** model (no external API to reach GPT/Gemini). See [`../../design/preregistration.md`](../../design/preregistration.md) §1, §3, §7.

## Resolved by Emil

- **Claude authors on the subscription (2026-07-02)** — see decision 10. Within-Claude axes: version (via `/model` switch) + tier/size; local models are the cross-family contrast; human is the far anchor.
- **Phase 1 pilot slice (2026-07-02):** Claude tiers `opus`/`sonnet`/`haiku` (subagents) + `llama3.2:3b` + the human query row — deliberately the always-available tiers so the pilot needs no `/model` switching. The version ladder + Fable + remaining locals join the full run.
- **Human query row = Emil hand-writes the queries** (2026-07-02) — a genuinely different-shape source, the honest ceiling; not model-drafted.
- **Public repo name = `EmilsLanguageShapeRetrieval`** (2026-07-02), branded to match the sibling repo; folder renamed.

## Still to settle in Phase 1 (small; nothing blocks scaffolding)

- Which Claude versions `/model` offers on the plan; whether subagents accept a version override.
- The exact **held-out local** judge model to pull.

## Consequences

- If Phase 4 shows no diagonal, Phases 5–6 shift from "explain the effect" to "confirm the null and understand why the pilot suggested one."
- Mirrors sibling repo `EmilsRecallIndexModelTest` conventions (CC BY-NC 4.0, `CITATION.cff`, `paper/PAPER.md`, `scripts/`, committed synthetic corpus, paired-bootstrap rigor) — except the root layout, deliberately cleaner here.
