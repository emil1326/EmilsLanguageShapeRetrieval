# Language-Shape and Retrieval

*A model that writes a note and later asks for it back seems to find it more easily than a different model asking for the same thing. This paper tests whether that is real, and if so, what it is made of.*

> ⚠️ **§6.7 "illusion" proof RETRACTED (2026-07-07 Fable audit, [`docs/decisions/0003`](../docs/decisions/0003-fable-audit.md)); superseded by §6.8.** The §6.7 residual was a scale artifact (flips sign on the preregistered log-odds link) measured with a degenerate probe. §6.8 is the corrected run — same-content competition, own-note recall queries, cross-family + tone shape variation — and finds a **nuanced** result: a small but **significant** semantic *self-recall* residual (+0.062), tone-matching that is **lexical**, and null within-family author-shape. §6.7 is kept for the record but its conclusion is void; read §6.8 for the current finding.

**Status: living draft; current finding in §6.8.** Sections 1–5 are the pre-data framing. §6 is a *chronological* arc — each subsection is an arm, and each was hardened (or, once, retracted) by an adversarial audit: §6.2 the model-query "diagonal" is un-probeable (model queries collapse to near-identical keywords and saturate); §6.5 real human queries show no *authorship* preference beyond lexical overlap; §6.7 the full human × model matrix — whose "illusion" conclusion is **retracted** (a scale artifact, see the banner above); §6.8 the **corrected instrument** (same-content competition + own-note recall queries + real cross-family and tone shape variation) and the current result — *a faint but significant semantic self-recall residual (+0.062), lexical tone-matching, null within-family*. Every result carries a fact-level bootstrap CI. The decisive next run — a conversation-**summary** note task (§8) rather than paraphrase — is untried and is expected to be where a real effect, if present, becomes measurable.

---

## Abstract

A model that writes a note and later asks for it back appears to retrieve it more easily than a different model — or a human — asking for the same thing, through a fixed third-party embedder. We test whether that "language-shape" advantage is real geometry or an artifact, holding semantic content fixed and the retriever (`e5-small`) fixed, with a BM25 lexical control throughout and fact-level bootstrap CIs. An early framing that the whole effect was "an illusion" did not survive an adversarial audit (§6.7 retracted: that conclusion rested on an additive residual that flips sign on the preregistered log-odds scale, and on a degenerate probe). The corrected instrument (§6.8) — **same-content competition** (only phrasing can break ties) with **own-note recall queries** (each author queries from what it wrote), across three model families and four deliberate style tones — gives a **nuanced** result. In the motivating scenario, a model recalling its **own** note prefers that note over same-content peers *beyond* lexical overlap: a small but **significant positive** semantic residual (self-pick e5 0.498 vs BM25 0.436; paired residual **+0.062, CI [+0.002, +0.120]**), which disappears with passage-derived queries. But it is faint and borderline; and the two effects that *look* strong are not geometric — deliberate **tone-matching** is real yet **lexical** (BM25 > e5, residual −0.056), and **within-family author** self-preference is **null** (−0.023, n.s.). **Bottom line:** there is a genuine but weak *semantic self-recall* effect, exactly where the original observation pointed; deliberate style and cross-model authorship do not move a paraphrase-invariant retriever beyond words. Crucially, the whole study measures notes that are *paraphrases* of a single passage, which §8 argues under-powers shape — the decisive instrument is a conversation-**summary** note task, still to run. Scope limits (single small embedder; paraphrase not summary; borderline significance) are in §8.

---

## 1. Motivation

This did not start as a hypothesis. It started as something noticed while running a persistent memory for an AI assistant. Notes get written into that memory by one model over time. Later, something queries the memory to recall the right note. When the model doing the asking is the *same* model that wrote the notes, recall is visibly better than when a different model — or a person — asks for the very same thing. The stored notes are identical. The retriever is identical. The only thing that changed is who phrased the request, and the one who phrased it in the same "voice" the notes were written in gets better results.

The first numbers were small and all from one model family, so they prove nothing on their own. They are only the reason to look. Written down honestly, they were: a note asked for by its own author landed at the very top most of the time; the same note asked for by a nearby model of the same family landed at the top less often; and a human asking in plain words did worst of all. The drop was sharpest at the tightest rank — top-1 — and softened as you allowed more results through. Suggestive, not conclusive. This study is the controlled version.

Why it matters beyond curiosity, for anyone building a memory that has to last:

- **Evaluation honesty.** If you measure a memory system's retrieval using queries written *by the same model that wrote the notes*, you may be measuring an upper bound — the same mind on both sides — not what real use looks like. The honest measurement needs a differently-shaped query source, ultimately a human.
- **Continuity across model upgrades.** A memory whose notes were all written by model *M* is, on this theory, coupled to *M*'s way of phrasing things. Swap *M* for its successor and the old notes stay *M*-shaped while new queries arrive in a new shape. If the effect is real, the accumulated memory retrieves worse *precisely because* the base model improved. For a system whose entire point is continuity across versions, that is a structural problem, and it is not the same as the well-known cost of swapping the *embedder* (Section 7) — re-embedding fixes that; it does not fix this, because the text itself carries the old shape.

## 2. The idea: a "shape" of language

The informal claim is that every model has a characteristic way of expressing an idea — not *what* it says but *how*: which words it reaches for, how it orders a sentence, its rhythm and punctuation, whether it runs terse or elaborated, how it hedges. Call that its **shape**. Humans have shapes too, more spread out and idiosyncratic. The strong version ("AI writes in a tight blob, humans in a spinning top") is not settled by the literature and we do not need it. The weak, defensible version is enough: text from a given model family is *separable* in embedding space from human text and from other families (Section 7). If that separability exists, then two texts that share a shape can sit closer together than their meaning alone would put them.

The retriever here, `e5-small`, is *trained* to ignore surface phrasing — it is a paraphrase/semantic-similarity model, built so that "the build breaks on accented paths" and "gradle fails when the user directory has an é in it" land in nearly the same place. So if a shape effect survives *that*, it is a **residual** surface sensitivity, not crude word-overlap. That makes it easy to miss and easy to mismeasure, which is why the design below is so careful.

## 3. The question, made precise

Three roles are usually blurred, and separating them is the whole method:

- **note-author** — the model that wrote the stored note.
- **query-author** — the model, or human, that phrases the recall query.
- **retriever** — the fixed embedder (`e5-small`) that matches query to note. It is a third party. It never changes across the study. (This is deliberately *not* a system where one model both writes and retrieves — that setup builds the alignment in on purpose; see Section 7.)

**Claim under test.** Holding the semantic content fixed and the retriever fixed, retrieval of a note by a query succeeds more when the note-author and query-author share a shape, and degrades as their shapes diverge — most sharply at the tightest ranks.

**The star is the diagonal.** Arrange every note-author against every query-author in a grid. The diagonal is "same model on both sides." The central question is how much higher the diagonal sits than the off-diagonal for the *same fact*, and — the part that is actually interesting — *why*.

## 4. Hypotheses

Stated in full, with the primary one first, in [`../design/hypotheses.md`](../design/hypotheses.md). In brief:

- **H1 — the diagonal (primary).** Same-author retrieval beats cross-author retrieval of the same-content note, strongest at top-1/MRR. The headline is the same-vs-cross HIT gap per rank, with a fact-level bootstrap CI. *A null here (CI crosses zero) is a real finding: it would mean the original observation was a small-sample, single-family artifact.*
- **H2 — migration cost.** Re-authoring a note with a different model, holding the query side fixed, degrades that note's own retrieval — the direct continuity number.
- **Decomposition (the "why").** A normalization ladder (strip punctuation → normalize length → paraphrase-normalize) applied before retrieval localizes *which* surface features carry the diagonal advantage.
- **Shape-vs-facet (the "real or illusion").** A test that separates genuine surface-shape alignment from the same model re-selecting the same salient angle when it both writes and asks.

## 5. Method

Full preregistered design in [`../design/preregistration.md`](../design/preregistration.md); metrics and statistics in [`../design/metrics.md`](../design/metrics.md). *This section is the original prereg; the instrument then evolved substantially under two audits — the corrected corpus (public MS MARCO passages), the mandatory e5−BM25 residual, and the same-content-competition + own-note-query design that the current result (§6.8) actually uses are documented in §6.0 and §6.8. Read §5 as the starting contract, §6 as what was actually run and why it changed.* The load-bearing choices:

**5.1 Hold content fixed (the pivot).** Define ~500 neutral fact **skeletons** — atomic facts as entities + relation + key detail, terse, in no model's prose style — derived from a real personal-memory vault by stripping each note's phrasing. Each author model rewrites *each* skeleton into (a) a note and (b) a realistic recall query, in its own natural voice, blind to every other model's output. Same content, N phrasings. The human query-author instead writes two variants per fact (a terse recall query and a full prompt-as-query). If instead each model invented its own facts, shape and content would be confounded and no correlation could be interpreted. Everything is built around this.

**5.2 Guard the pivot.** For every generated note/query we check content-fidelity *against the skeleton* — does it still assert the same entities, relation, and detail, without adding content that changes the fact? Pairs that drift are dropped and the drop rate is reported, not hidden. The check is done by a model that is **not** one of the author models, to avoid a model grading its own family.

**5.3 The retrieval matrix.** For each note-author *A*, the corpus is *A*'s notes plus a shared, fixed **distractor pool** of unrelated notes. For each query-author *B*, run *B*'s queries against *A*'s corpus through `e5-small` (with the mandatory `query:`/`passage:` prefixes). Each cell records HIT@{1,4,6,10} and MRR: does *B*'s query for fact *f* retrieve *A*'s note for *f*. Fill the whole grid, plus a human query row. The distractor pool's *hardness* is calibrated first (Phase 2) so the task is not trivially at ceiling — if every diagonal cell scores ~1.0, nothing can be detected, and getting this right is the single biggest threat to finding any signal.

**5.4 Measure shape on an independent axis.** Shape-distance between models is measured *without* the retrieval embedder, to avoid making the correlation partly definitional. Primary axis: **stylometry** — function-word distribution, sentence-length distribution, punctuation rates, type-token ratio → a model-to-model distance matrix. It is cheap and genuinely independent of `e5`. Secondary: centroid distance under a *different* embedder (`nomic-embed-text`). Cross-perplexity is optional and only if local logprobs turn out reliable.

**5.5 Statistics.** The unit of analysis is the **fact**, not the matrix cell. HIT is modeled with fact-level observations and bootstrap CIs resampled over facts; the same-vs-cross contrast is paired within fact. The across-pair Spearman ρ(shape-distance, HIT) is reported but treated as **secondary/exploratory**, because even the full author roster is too few independent points to carry a pair-wise correlation. We preregister the matrix, the primary estimand, and the primary shape axis before any data is generated, and do not swap them afterward.

## 6. Results

**Status.** §6 is chronological: §6.0–6.4 are the vault pilot (and the audit that corrected it); §6.5–6.7 the public-data arms with real MS MARCO human queries (§6.7's "illusion" conclusion **retracted** — see the banner); §6.8 is the corrected instrument and the **current finding**. Reading straight through shows how each conclusion was stress-tested and, where wrong, withdrawn. All intervals are fact-level bootstrap 95% CIs (10k resamples).

### 6.0 Method corrections from the pilot audit

An independent adversarial audit — two fresh models given the code but not the author's analysis ([`../docs/decisions/0002-pilot-audit-and-method-corrections.md`](../docs/decisions/0002-pilot-audit-and-method-corrections.md)) — voided the first smoke test and hardened §5:

- **Self-distraction corpus** replaces §5.3's shared distractor pool. A query retrieves the target note from the note-author's *own* notes for every other fact. Distractors are then same-author, same-language, same-condition by construction — dissolving the two confounds that voided the smoke test (source-note contamination and an English-notes-vs-franglais-distractors language split).
- **A lexical control (BM25) is mandatory.** `e5` alone cannot separate shape from word-overlap. Every effect is reported as the **residual = e5 author-effect − BM25 author-effect**, with a CI; the bare `e5` number is never the claim. (This supersedes the stylometry-axis framing of §5.4 for the primary estimand.)
- **The fidelity gate runs first** and checks both over- **and** under-inclusion.

### 6.1 Corpus & content-fidelity

672 neutral skeletons were stripped from the real vault; a 100-fact stratified slice (100 clusters, 81 human-queryable) drove generation from opus/sonnet/haiku in two conditions: `default` (clean-room native voice) and `custom-lang` (the user's own `CLAUDE.md` style guide injected *explicitly*, so style is a logged variable, not ambient contamination). Blinded Fable-5 fidelity, both directions:

- The "record only the fact, add nothing" instruction **held**: over-inclusion ≈ 0 (1 note of 599).
- Content held fixed for **opus/sonnet** (98–100% faithful, both conditions).
- **haiku drops content under `custom-lang`** — 67% faithful vs 91% `default`: style-guide pressure makes the small model compress and lose the detail. A finding in its own right; those notes are filtered.

### 6.2 The diagonal (model self-retrieval): a clean null — and *why* it is uninformative

Self- vs cross-model retrieval of the same fact, model queries, self-distraction corpus, HIT@1:

- residual **−0.005, CI [−0.017, +0.005]** (`default`); **−0.009, CI [−0.025, +0.006]** (`custom-lang`). No same-author advantage, tight around zero.

But two diagnostics show this null says nothing about whether shape exists — the *probe* is degenerate:

- **Model queries carry almost no author shape.** Different models' queries for the same fact are **0.95 cosine / 0.55 Jaccard** similar — "write a search query" collapses every model onto the same terse keywords. There is no shape *in the query* to produce a diagonal.
- **The task saturates.** HIT@1 ≈ 0.99, because a model's query restates the very fact it was generated from and retrieves trivially. No headroom to detect anything.

So H1, *tested with the model's own queries*, is not a null result — it is un-measurable: the queries are both shapeless and content-matched. The original "a model retrieves its own notes better" framing does not survive contact with a controlled probe made of model queries.

### 6.3 Style alignment (autonomous proxy): still at the ceiling

Regenerating the model queries *in the user's style* and testing whether a style-matched query beats a style-mismatched one (residual over BM25) does not escape the ceiling: at most a faint **+0.018, CI [−0.010, +0.052]** for English queries (crosses zero), null for franglais. Model queries cannot probe alignment even when styled — the same saturation wall.

### 6.4 The live question — user-style alignment with human queries *(pending)*

Everything above points to one instrument: a **human** query-author. Human queries are symptom-side, low in content-overlap, and in a genuinely different (and, here, franglais) shape — the pilot's own numbers put them near ~0.6 HIT@1, not ~0.99, i.e. real headroom. The reframed, preregistered headline: **does the user's real query retrieve the style-matched (`custom-lang`) note better than the plain (`default`) note, beyond BM25?** — the controlled form of the original observation, and the one arm the model side cannot stand in for. The analysis is built and validated on synthetic input; it awaits the human query set.

### 6.5 Authorship, with real human queries (public data) — the first real test

The vault arms could not test the hypothesis (model queries are degenerate, §6.2–6.3). A public dataset supplies the missing instrument — **real human queries** — at scale. From MS MARCO v1.1 we take 150 real search queries, each with its human-written gold passage; opus/sonnet/haiku each rewrite the passage in their own voice, content held fixed (fidelity-clean: opus 150/150, sonnet 149, haiku 147 faithful; 146 fully-matched facts). Each real human query retrieves the gold note — human-written vs AI-rewritten — from a self-distraction corpus of 150 focus notes + 3,005 unrelated human passages (HIT@1 ≈ 0.95, off the ceiling).

**Result — no semantic preference for human-authored notes.** The human note's advantage over the AI rewrites of *identical content* is **+0.011 at HIT@1 (CI [−0.011, +0.034]) and +0.007 on MRR (CI [−0.008, +0.021]) — not significant** on the semantic retriever. It is significant only on **BM25** (+0.094 HIT@1) — pure word-overlap, and partly a gold-*selection* artifact (MS MARCO passages are chosen for lexically matching their query). e5, being paraphrase-invariant, discounts that overlap, which makes the e5−BM25 residual mechanically negative (−0.082); that sign is expected, not a result. Point estimates even run marginally *toward* the AI notes (opus 0.967 ≥ human 0.960), well inside noise.

**Scope — this is authorship, not style-alignment.** Here the query and the note do **not** share a voice (a telegraphic search query vs a prose passage or its prose rewrite), so this arm answers *"does it matter for retrieval that a memory note is AI-written rather than human-written?"* — and on a semantic retriever the answer is **no, beyond lexical overlap (upper bound ~3–4 pp at HIT@1)**. Useful for memory-system builders: AI-authored notes are not a retrieval liability under e5. It must **not** be read as "language shape doesn't matter" — the shared-shape/style-alignment mechanism of §6.4 is untouched by this arm.

### 6.6 The style-alignment headline is still open

§6.4 — *does a note written in a person's own voice retrieve that person's own queries better, beyond lexical* — remains the one untested claim, and the only arm that reproduces the original observation. It needs paired **same-author query + note** (shared voice by construction): either the study author's own ~36 queries against his style-matched (`custom-lang`) notes, or a public corpus where one human writes both the question and the answer (e.g. self-answered forum threads). Until one of those runs, style-alignment is **neither supported nor refuted**.

### 6.7 The full note-author × query-author matrix — ⚠️ conclusion RETRACTED (superseded by §6.8)

> **This section's "illusion" conclusion is void** (Fable audit, `docs/decisions/0003`): the negative e5−BM25 residual below is an *additive* comparison of self-pick/HIT gaps sitting at very different baselines, and it flips **positive** on the preregistered log-odds scale; the "no self-preference" reading also used the degenerate model-query probe of §6.2. The matrix and numbers are kept for the record and are correct *as computed*; only the inference ("the shape is an illusion") is withdrawn. §6.8 is the corrected version.

The arms above left one cell empty: the *same* note queried by its own author vs by a human. On the public corpus we add model queries (opus/sonnet/haiku) beside the real human queries, closing the full 4×4 (each cell: query-author B's query retrieving note-author A's note; self-distraction + 3,005 distractors). HIT@1, rows = query-author, columns = note-author:

| ask ↓ / note → | human | opus | sonnet | haiku |
|---|---|---|---|---|
| **human**  | 0.960 | 0.967 | 0.946 | 0.932 |
| **opus**   | 0.987 | 0.987 | 0.987 | 0.973 |
| **sonnet** | 1.000 | 1.000 | 1.000 | 0.993 |
| **haiku**  | 0.973 | 0.980 | 0.987 | 0.980 |

Two readings. **(i) The observation reproduces** — the human-query row is the lowest in every column: a human query retrieves worse than any model's, on the same notes. **(ii) But it is a query-author effect, not a diagonal** — retrieval tracks *who wrote the query* (sonnet > opus > haiku > human), uniformly across note-authors; a note is not preferentially retrieved by its own author (opus's notes are retrieved *better* by sonnet's queries than by opus's). Over the three model note-authors: own-query vs human-query **+0.040 [+0.018, +0.067]** (real); own-query vs other-*model*-query **+0.002 [−0.002, +0.008]** (null).

And that model-vs-human gap is **lexical + informativeness, not shape**: it is *larger* on BM25 (+0.130) than on e5 (+0.040), so the e5−BM25 residual is significantly negative (**−0.090 [−0.149, −0.031]**; −0.068 at HIT@5). The semantic retriever *shrinks* the advantage — no geometric residual survives. (The model queries were written *from* the passage, so they share its vocabulary and are more on-target than a real search — an informativeness edge that inflates the raw gap — and even with that thumb on the scale, no shape residual appears.)

**~~This is the study's central result: the "shape" is an illusion.~~** *(Retracted — see the box at the top of §6.7 and the corrected finding in §6.8.)* The reading was: the same-author advantage decomposes into word-overlap + query informativeness with no residual geometry. It is withdrawn because the residual's sign is scale-dependent and the probe was degenerate.

**Robustness — the hard corpus.** The numbers above sit high (HIT@1 ~0.9–1.0) because a random distractor pool is topically sparse (≈one query-relevant note per query). To rule out a ceiling artifact we rebuilt the corpus with **8,828 query-competitive hard negatives** (for each query, its top-120 e5-nearest passages from a 15k MS MARCO pool — genuine competitors, not random noise). The task becomes real (human-query HIT@1 → 0.89 on e5; BM25 → 0.61–0.75; MRR is ceiling-free), and **the verdict strengthens**: self-vs-human widens on e5 (+0.084) but widens *more* on BM25 (+0.196), so the residual is *more* negative — **−0.111 [−0.182, −0.042]** at HIT@1, **−0.130** at HIT@5, ≈−0.11 on MRR (no ceiling, so not an artifact). Self-vs-other-model stays null (+0.004). Under real difficulty the model-vs-human edge is *even more* clearly lexical — the semantic retriever discounts the word-overlap lead harder, rather than surfacing a hidden shape.

### 6.8 The corrected instrument: same-content competition + own-note queries

Following the Fable audit ([`docs/decisions/0003`](../docs/decisions/0003-fable-audit.md)), we rebuilt the test to what it should always have been: **same-content competition** (only phrasing can decide the ranking, so no content-separation ceiling) with **own-note recall queries** (each author queries from *what it wrote*, the actual memory-recall scenario), across **real shape variation** — three model families (llama/qwen/gemma, via Ollama) and four deliberate *tones* per Claude author (formal/casual/terse/franglais). Each cell is a self-pick rate against a fixed chance baseline, with the BM25 lexical control; because e5 and BM25 self-pick share the *same* chance baseline, their paired difference is a clean, scale-safe read (fixing the artifact of §6.7).

| test | chance | e5 | BM25 | **e5−BM25 residual (paired)** | reading |
|---|---|---|---|---|---|
| **1 — self-recall** (own-note query, cross-family) | .333 | .498 | .436 | **+0.062 [+0.002, +0.120]** | **real, positive** |
| 2 — tone alignment (query-tone picks note-tone / 4) | .250 | .492 | .548 | −0.056 [−0.081, −0.031] | lexical |
| 3 — within-family author (opus/sonnet/haiku) | .333 | .399 | .422 | −0.023 [−0.048, +0.001] | null |

**The result is nuanced, not a flat null.** *Test 1 is the finding:* when a model recalls its **own** note, e5 prefers that note over same-content peers **more than word-overlap explains** — a positive, significant semantic residual, and the study's first real geometric signal. It sits exactly in the motivating scenario (a model recalling its own writing), and it **vanishes** with passage-derived queries (e5 0.373 ≈ chance) — it is specifically the *self-recall* case. *But it is small and borderline* (CI lower bound +0.002), it appears only with own-note queries, and it is measured under a **paraphrase** task that §8 argues under-powers shape. *Test 2:* deliberate tone-matching produces a strong self-pick, but it is **lexical** — BM25 exceeds e5, so the semantic retriever discounts it. *Test 3:* within-family (all-Claude) author self-preference is **null**.

**Honest bottom line (this replaces §6.7's "illusion").** There is a faint but real *semantic self-recall* effect — a model's own recall query aligns with its own note's shape beyond lexical overlap — while deliberate style and cross-model author identity do **not** move a paraphrase-invariant retriever beyond words. The effect is exactly where the original observation pointed, and exactly as weak as a paraphrase task would predict; the decisive test is the conversation-**summary** instrument of §8, not another paraphrase run.

## 7. Related work *(summary; full map with links in [`../docs/brief.md`](../docs/brief.md) §7)*

Four established lines plus a framing bound this, and the contribution is their synthesis, not any one component:

- **Synthetic-vs-real query shift.** LLM-generated queries are known to inflate retrieval numbers versus real users. That is the closest neighbor to our eval-honesty point, but it is framed as *synthetic vs real style*, not *author-model shape*.
- **LLM self-preference — in judging.** Models favor their own generations when acting as a judge, linked to self-recognition. Our claim is the analogue in *retrieval*, and the honest counter is that self-preference may not transfer from judging to retrieval — which is part of what we test.
- **Human-vs-AI embedding geometry.** The geometric substrate under "shape": model-family text is separable by origin in embedding space. We rely only on separability, not on the contested "which is more homogeneous."
- **Embedder migration.** Swapping the *embedder* degrades retrieval unless you re-embed. Our migration hypothesis is orthogonal: swap the *author*, hold the embedder — re-embedding does not help, because the text carries the old shape. That is the gap.
- **Generative retrieval (retriever = author).** When one model both writes and retrieves, query↔note alignment is designed in. Our third-party fixed embedder is the opposite end, which is exactly why a residual shape effect here would matter.

## 8. Limitations & threats to validity *(living; started now, honest by policy)*

- **The note task is a paraphrase, not a summary — likely the biggest under-estimate of shape (raised by Emil, 2026-07-07).** A real agent memory is not a rewrite of a single fact; it is formed by **summarizing a whole section of a conversation** into a stored note — deciding *what to keep, what to drop, how to compress and frame it*. Those selection/compression choices are precisely where a model's "shape" expresses itself most strongly. Our design instead has each author *rewrite one short passage*, which pins the content and leaves little room for the compressive, selective judgment that defines memory formation — and empirically several authors (especially the local models) barely reshaped the passage at all, so the notes carry little author-signal to detect. This means the study, as built, probably **under-estimates** the effect. The natural stronger instrument — deferred, to return to: give every author the *same multi-turn transcript* and have each write the memory note it would actually store, then run the identical retrieval/quartet matrix on those summaries. Summaries should diverge in shape far more than paraphrases, which is where an author-shape retrieval effect, if real, would finally have room to appear.


- **Content-fixed vs natural-shape tension.** Forcing every model to write from the same terse skeleton risks flattening the very shape we want to measure; letting them run free risks a stronger model smuggling in extra content. The fidelity check manages this but cannot fully dissolve it. We watch the drop rate from both ends.
- **Absolute difficulty (e5 stays ~0.9 even hard).** Our corpus is ~9k passages with mined hard negatives, not the 8.8M-passage full MS MARCO where e5-small sits at ~0.3–0.4 MRR. e5 handles our distinctive gold answers well, so the semantic HIT numbers are high in absolute terms; the *contrasts* (residual, MRR, self-vs-other) are what carry the claim, and they hold and strengthen under the hardest corpus we built. A full-scale index would very likely reinforce the same direction (the residual grew, not shrank, as difficulty rose), but we did not run it.
- **Model queries were content-derived (informativeness edge, §6.7).** In the matrix arm each model wrote its query *from* the passage, so its query shares the note's vocabulary and is more on-target than a real human search — inflating the model-vs-human gap. This is a confound *for the size of that gap*, but it cuts toward the conclusion: even with the thumb on the scale, the e5−BM25 residual is negative (no shape). A blind-query design (model queries a symptom, never the note) would tighten the raw gap; it would not create a geometric residual.
- **Model queries are a degenerate probe (established in the pilot, §6.2).** Asked to "write a search query," different models converge on near-identical terse keywords (0.95 cosine) and restate the source fact, saturating the task at ~0.99 HIT@1. This means the model-vs-model diagonal cannot be measured from model queries at all — not that it is absent. The consequence is structural, not a tuning problem: the study's testable signal lives entirely on the human (and cross-family) query side, which is where §6.4 now sits.
- **Query-side content leak.** When a model writes a recall query it also *chooses which facet* of the fact to ask about, and that choice correlates with the model — so off-diagonal degradation could be facet mismatch, not shape distance. The shape-vs-facet arm (Phase 6) exists precisely to separate these.
- **Small N of authors.** Even with the full roster (~9 Claude versions + 4 local), that is few points for any across-pair correlation; hence the diagonal contrast, not ρ, is the headline. The Claude version ladder is the densest, most controlled slice of it.
- **Human anchor is a single person.** One human is one draw from the human distribution; the human row is an anchor, not a population estimate.
- **Generation is not bit-deterministic.** Neither the local models nor subscription-generated Claude output reproduces bit-for-bit, so the committed corpus is the reproducibility anchor — results are reproducible from the *data*, not by re-running generation. The generation harness (Claude Code subagents carry an agent system prompt) is a shared confound across the Claude authors — noted, held constant, and reported.
- **Effect may be scale / family specific.** The observation is on Claude, and the Claude version ladder is the real-world-relevant axis; the local cross-family models test whether it generalizes. A signal on Claude but a null across families (or the reverse) is a finding, not a failure, and the paper states it rather than overclaiming in either direction.

## 9. Reproducing

Results reproduce from the **committed corpus** (generation is not bit-deterministic; the data is the anchor). Retriever is `intfloat/multilingual-e5-small`, CPU, offline. Everything is fact-level bootstrap (10k, seeded).

**Data** (`corpus/public/`): `passages.jsonl` (150 MS MARCO v1.1 real query + human passage pairs), `notes.jsonl` / `queries.jsonl` (opus/sonnet/haiku rewrites & queries × {default, formal, casual, terse, franglais}), `local_notes.jsonl` / `local_queries.jsonl` / `local_recall.jsonl` (llama3.2:3b, qwen3.5:4b, gemma4:e2b — notes, passage-queries, own-note recall queries), `distractors.jsonl` + `hard_negatives.jsonl` (3,005 random + 8,828 e5-mined query-competitive). Vault pilot corpus in `corpus/skeletons*.jsonl`, `corpus/pilot/`.

**Scripts** (`scripts/`): `analysis_quartet.py` → §6.8 (the current result; same-content competition, own-note queries, tones); `retrieval_matrix.py` → §6.7 (full matrix, retracted-but-kept); `retrieval_public.py` → §6.5; `retrieval.py` → §6.2–6.4 (vault pilot); `gen_local.py` → local cross-family generation via Ollama (one model resident at a time — see the crash note in `docs/decisions/`). Outputs in `results/*.json`.

**Audit trail:** `docs/decisions/0002` (pilot audit → self-distraction + BM25), `docs/decisions/0003` (Fable audit → §6.7 retraction + the corrected instrument, with its reproduction scripts).

**To re-run the current finding:** `python scripts/analysis_quartet.py` (CPU, ~2 min) → prints Tests 1–3 with paired residuals, writes `results/analysis_quartet.json`.

---

*Changelog.* `0.5.1-coherence` (2026-07-07) — full consistency pass: status/§6-status rewritten to the corrected arc, §6.7 marked retracted in-place (header box + struck 'central result'), §5 flagged as prereg-not-final, §9 Reproducing filled (data + scripts + audit trail).  `0.5-corrected` (2026-07-07) — Fable audit retracts §6.7; §6.8 corrected instrument (same-content quartet + own-note queries + cross-family/tone shape): a faint-but-significant semantic self-recall residual (+0.062), lexical tone-matching, null within-family; Abstract rewritten; §8 adds the paraphrase-vs-summary limit.   `0.1-scaffold` — sections 1–5, 7, and the limitations skeleton written pre-data; results pending per ROADMAP. `0.2-staged-pilot` (2026-07-04) — §6 filled with the corrected method (audit) + 100-fact pilot: fidelity drop rates, the degenerate model-diagonal null with its two-cause diagnosis, the style-alignment proxy ceiling, and the reframed human-query headline (pending). `0.3-public-arm` (2026-07-04) — §6.5 real-human-query test on MS MARCO: no semantic preference for human- over AI-authored notes beyond lexical (authorship, not style); §6.6 scopes the still-open style-alignment headline honestly. `0.4-matrix` (2026-07-07) — §6.7 the full note-author × query-author matrix (real human + model queries): the motivating effect reproduces but is lexical + query-informativeness, not embedding-shape (residual −0.090), with no same-family self-preference; Abstract written; verdict = the shape is largely an illusion. `0.4.1-hard-corpus` (2026-07-07) — §6.7 robustness: re-ran the matrix on 8828 query-competitive hard negatives; task becomes realistic and the negative residual (no-shape) result strengthens.
