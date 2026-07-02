# Hypotheses

Ordered by priority. H1 is the headline; the decomposition and shape-vs-facet arms are what turn "there's an effect" into "here's what it is." Each states what would **confirm** it and — non-negotiable — what would **refute** it.

## H1 — The diagonal (primary)

**Statement.** Holding content and retriever fixed, a note retrieves better when the query-author is the *same* model as the note-author than when it is a different model, for the same fact. The advantage is largest at the tightest ranks (top-1, MRR) and softens as k grows.

**Primary test.** Same-author minus cross-author HIT@k, per rank, aggregated over facts, paired-bootstrap CI resampled over facts.

**Confirms.** Diagonal-gap CI clears zero and is positive, largest at k=1.
**Refutes.** Diagonal-gap CI crosses zero at all ranks → the original observation was a small-sample / single-family artifact. **This is a valid, publishable outcome and will be reported as plainly as a positive one.**

## H2 — Migration cost (the practical stake)

**Statement.** Fixing the query side and re-authoring a note with a *different* model degrades that note's own retrieval, versus the same-author baseline. This is the continuity risk for a memory that outlives a model version.

**Primary test.** With query-author held fixed (a held-out model, and separately the human row), the mean retrieval drop (pp) when the note-author differs from the note's "native" author, at fixed content.

**Confirms.** A positive, CI-clear migration drop.
**Refutes.** Drop CI crosses zero → author migration does not measurably hurt retrieval at fixed content; re-authoring is safe. Also a real finding, and a reassuring one for anyone running such a system.

**Distinct from embedder migration.** This holds the embedder fixed and varies the author. Re-embedding cannot fix it because the *text* carries the old shape. See [`../EXPERIMENT.md`](../EXPERIMENT.md) §7.4.

**Expect the adjacent-version drop to be small — and don't headline it.** The Claude version ladder (Opus 4.5→4.8) is the real-world-relevant migration scenario, but adjacent versions are the *smallest* shape gap in the whole roster, and e5-small is paraphrase-invariant, so the per-step drop may be below what K≈100 binary HITs can resolve. Report it, but treat the **full-swap drop across the widest usable gap** (e.g. an old model's notes queried by the current model, and the human row) as the interpretable number. A flat adjacent-version ladder is only meaningful *given* the pilot has already shown the instrument resolves the wide contrast — otherwise "no version effect" is indistinguishable from "instrument too blunt." See `preregistration.md` §1 → "where the signal lives".

## Decomposition — what the shape is made of (the "why")

**Question, not a directional hypothesis.** *Which* surface features carry the diagonal advantage?

**Test.** Apply a normalization ladder to both note and query *before* retrieval and re-measure the diagonal gap after each rung:
1. strip / normalize punctuation
2. normalize sentence length (e.g. re-segment to a fixed target)
3. lowercase + flatten function-word idiosyncrasy
4. full paraphrase-normalization (a neutral model rewrites both sides to a canonical style)

**Reading it.** The rung that most shrinks the gap names the shape's carrier. If the gap survives everything until (4), the shape is deep and not reducible to cheap surface features — itself an interesting result. If (1) alone halves it, the "shape" is substantially punctuation rhythm.

## Shape-vs-facet — real, or the same mind picking the same angle (the "illusion")

**The alternative to rule out.** A model may retrieve its own notes well not because of surface *shape* but because, being the same mind, it re-selects the same *facet* of a fact when it writes the note and when it later asks — an angle/content alignment masquerading as shape.

**Test.** Take a model's own query and have a *different* model rephrase it into that other model's shape while **preserving the facet/angle**. Re-run retrieval against the first model's note.
- If the self-advantage **survives** the reshaping → it was facet/content selection, not surface shape.
- If it **collapses** → it was surface shape.

This is the most direct answer to "real or illusion" in the terms the project was posed in, and it is a first-class arm.

## H3 — Reranking as mitigation (optional, only if time)

**Statement.** A cross-encoder / learned reranker over the top-k re-closes a shape gap that raw cosine leaves open (a prior hint from the memory-router work: a cross-encoder on the full body rescued symptom→cause misses).

**Test.** Re-score the top-k of shape-mismatched cells with a cross-encoder; measure gap reduction.
**If confirmed.** Reranking is a shape-agnostic mitigation — practically useful for the migration problem. Marked optional so it never blocks the core result.
