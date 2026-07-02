# EXPERIMENT — Language-shape alignment and retrieval success

*Self-contained brief. A fresh autonomous agent on the tower (local multi-model + GPU) executes the whole
sequence from this file alone: build the content-fixed multi-author corpus → run the retrieval matrix →
measure shape-distance on an independent axis → correlate → write PAPER.md that confirms or refutes.
A negative result is a valid result. The objectivity guard-rails (§8) are load-bearing — an autonomous agent
with no oracle self-deceives; the design is built to make that hard. Companion overview (origin of the idea,
not required to run this): `concept/language-shape-and-retrieval.md` in mira-core.*

## 0. The idea, in full

Every model has a **shape of language** — a characteristic way of expressing an idea: word choice, ordering,
rhythm, sentence structure, punctuation, how terse or elaborated. It is personal to the model (and varies by
family, size, vendor, and even training seed). Humans have a shape too — the informal image is a *spinning
top* (idiosyncratic, spread) versus AI's *blob* (a tighter region); the literature (§7.3) makes the weaker,
defensible version precise: model-family text is **separable/clusterable** from human text and from other
families in embedding space.

Three distinct layers matter, and they are usually conflated:
- **note-author** — the model that WROTE the stored memory (for mira-core: Claude/Opus, over months).
- **query-author** — the model (or human) that phrases the retrieval query.
- **retriever** — the embedder that matches them. In mira-core this is **e5-small, not an LLM** — a fixed
  third party. (In generative-retrieval / DSI systems the retriever is itself an LLM; §7.5.)

**The claim.** When the note-author and the query-author share a shape (same model, or same family), their
texts land **closer in the retriever's space than their semantic content alone would justify** — so retrieval
succeeds more often. When the shapes diverge, retrieval degrades, worst at the tight ranks (top-1). e5 is
*trained* to be phrase-invariant (a paraphrase/semantic-similarity model), so this is a **residual** surface-
shape sensitivity, not crude lexical overlap — which makes it easy to miss and easy to mismeasure.

**Two consequences, both real for a persistent personal-memory system:**
1. **Eval inflation.** Evaluating retrieval with LLM-generated queries over LLM-written notes measures an
   *upper bound*, not real performance — same mind on both sides. The honest measure needs a *different-shape*
   query source (a human).
2. **Continuity risk (the one that matters for Mira).** A memory whose notes are written by model M is
   *shape-coupled* to M. Swap the base model (M → its successor) and the accumulated notes stay M-shaped while
   new queries arrive in a new shape → old memories retrieve worse. For a system whose entire purpose is
   continuity across model versions, this is structural. Note this is **distinct** from the known
   embedder-migration problem (§7.4): there the text is unchanged and re-embedding fixes it; here the *text
   carries the retired model's shape* and re-embedding does **not** fix it.

**Preliminary signal (mira-core, all-Claude, tiny N, suggestive only, NOT a result):** the same idea (an
Opus-written note), queried by progressively more different minds, drops monotonically —
HIT@6 **1.00** (Opus→Opus) / 0.93 (Sonnet→Opus) / any-relevant@6 0.85, top-1 **0.55** (human→Opus) — worst at
rank-1. And an Opus-vs-Sonnet A/B on the *same* notes had **near-equal lexical overlap** (0.187 vs 0.195) yet
different HIT — so what moved was the shape beneath the words, not the words. This study tests whether that
gradient is real, controlled, and **cross-family** (all our points are Claude), and quantifies the migration
risk it implies.

## 1. The one pivot that makes this mean anything — ISOLATE SHAPE FROM CONTENT

The claim is *at equal semantic content and a fixed embedder…*. So hold content fixed, vary only authorship.

- Define **K fixed content specs** — atomic facts as a NEUTRAL skeleton (entities + relation + key detail,
  terse, no model's prose style; e.g. `{fact: "gradle build fails when the user path contains an accent";
  detail: "argfile re-expands the accented path; fix = subst to an ASCII drive letter"}`). ~60–120 facts.
  Draw them from real mira-core note *content* (strip the phrasing) or hand-author neutral skeletons.
- Each of **N author-models** rewrites EACH fact into (a) a NOTE (title+summary+body, that model's natural
  style) and (b) a realistic recall QUERY for it. Same content, N phrasings.
- If instead each model invents its own facts, content and shape are confounded and every correlation is
  uninterpretable. **This is the pivot. Build the whole study around it.**

## 2. Hypotheses

- **H1 (shape↔retrieval).** Holding content + embedder fixed, retrieval success of a note given a query
  correlates negatively with the shape-distance between the note-author and query-author models. Diagonal
  (same author) = ceiling; off-diagonal degrades with distance; human query-author = far end. Expect the
  effect strongest at top-1 / MRR (tight ranks).
- **H2 (migration — the money result).** Holding query-author + embedder fixed and re-authoring a note with a
  different model degrades that note's own retrieval. Quantifies the continuity risk. First-class arm, not an
  afterthought — it is the part with no prior-art coverage.
- **H3 (optional, if time).** Does a learned reranker / cross-encoder over the top-k *re-close* a shape gap
  that raw cosine leaves open? (mira-core finding: a cross-encoder on the full body rescues symptom→cause
  misses.) If yes, reranking is the shape-agnostic mitigation.

## 3. Bar / what a result looks like

Not a threshold — a *curve* and an *effect size*. Report Spearman ρ between shape-distance and HIT@k across all
author pairs (with bootstrap CI), the diagonal-vs-offdiagonal HIT gap, and for H2 the mean retrieval drop (pp)
from same-author to cross-author at fixed query side. **The effect may be null** — if so, say so plainly (it
means the mira-core gradient was an all-Claude / small-N artifact, which is itself worth knowing).

## 4. Method — arms

- **Arm A — content-fixed multi-author corpus.** N models × K facts → N note-sets + N query-sets, same
  content. Blind (no model sees another's output). Store provenance (fact_id, author_model, kind).
- **Arm B — retrieval matrix (fixed embedder).** For each note-author A: corpus = A's K notes + a shared fixed
  **distractor pool**. For each query-author B: run B's K queries against A's corpus via the FIXED embedder
  (e5-small, mira-core's; + ≥1 other embedder for robustness — is the effect e5-specific?). Cell
  HIT@{1,4,6,10}, MRR (A,B) = does B's query for fact f rank A's note for f. Fill the full N×N (+ human row).
- **Arm C — shape-distance on an INDEPENDENT axis (avoid circularity).** Do NOT measure shape-distance with
  the embedder you retrieve with — that makes the correlation partly definitional and reviewers discount it.
  Use an independent axis (≥1, ideally 2, state the imperfection): (i) **stylometry** — function-word
  distribution, sentence-length distribution, punctuation rates, type-token ratio → distance matrix;
  (ii) a **different embedder's** centroid distance between each model's text; (iii) **cross-perplexity** —
  perplexity of model A's text under model B (needs logprobs; local models give them).
- **Arm D — migration (H2).** Fix the query side (a) to a held-out model and (b) to the human queries; vary
  note-author; measure the retrieval drop of same-content notes vs the same-author baseline. The direct
  continuity test.
- **Human anchor.** One query-author "row" = real human recall queries for the K facts (Emil, or a person).
  The maximally-different shape and the honest ceiling the memory system actually faces.

## 5. Setup

- **Models (N):** local, spanning family / size / vendor / training-seed (the axes that define "shape") — e.g.
  Qwen2.5, Llama-3.x, Mistral, Gemma, Phi, at ≥2 sizes where feasible; ideally two seeds of one model to
  isolate seed-level shape. Add a Claude tier via API if available — mira-core notes are Claude-shaped, so a
  Claude author is the real-world-relevant point. Pin versions.
- **Embedder:** intfloat/multilingual-e5-small (mira-core's), mandatory `query:`/`passage:` prefixes;
  + one other (e.g. bge-m3 or e5-base) for robustness.
- **Corpus:** K facts (§1) + a distractor pool ≥300 unrelated notes (the memory-router synthetic vault works —
  off-topic to these facts). Held constant across all cells.
- **Determinism:** fixed seeds; low temperature for generation (we want each model's *typical* shape, not
  sampling noise); store everything with provenance.

## 6. Metrics (track many at once — do NOT collapse to one BEST)

Per (A,B) cell: HIT@{1,4,6,10}, MRR. Aggregate: Spearman ρ(shape-distance, HIT@k) with bootstrap CI, per k and
per shape-axis; diagonal-vs-offdiagonal gap; H2 migration drop (pp). Publish the full N×N **heatmap** — the
shape of the matrix IS the result. A multi-metric dashboard, not a single number.

## 7. Prior art — the full map (self-contained; cite, don't re-derive)

The phenomenon decomposes into four established literatures + a generative-retrieval framing. The COMPONENTS
are known; the SYNTHESIS (author-model shape as a retrieval-eval confound via a third-party embedder, and
author-model migration as a persistent-memory continuity risk) does not appear to be a named line — that is
the contribution.

**7.1 Synthetic-vs-real query distribution shift (retrieval eval).** Established that LLM-generated queries
inflate retrieval numbers and the advantage collapses on real users — the closest frame to our eval-inflation
consequence, but framed as *synthetic-vs-real style*, not *author-model shape*.
- The Coverage Illusion (LLM-augmented ~93–95% on synthetic → ~72% on real; real queries terser, median ~4 vs
  ~6 words) — https://arxiv.org/pdf/2605.27220
- Exploring the Nexus Between Retrievability and Query Generation Strategies (retrieval-bias studies "lack
  validation of their query-generation methods as accurate representations of real users") — https://arxiv.org/pdf/2404.09473
- Impact of the Query Set on the Evaluation of Expert Finding Systems (expert-authored docs as queries give
  different results than topic queries; doc-vs-short-query representation mismatch) — https://arxiv.org/pdf/1806.10813

**7.2 LLM self-preference — in JUDGING, not retrieval.** Models favour their own generations; mechanism =
equating quality with per-token likelihood → same-family preference; correlates with self-recognition. The
analogue of our claim, but in the judge setting — and it may NOT transfer to retrieval (the honest counter).
- LLM Evaluators Recognize and Favor Their Own Generations — https://arxiv.org/html/2404.13076v1
- LLMs are Biased Evaluators But Not Biased for Retrieval Augmented Generation (self-preference does not
  clearly transfer to RAG — the counterpoint to weigh) — https://arxiv.org/pdf/2410.20833
- Evaluation of Attribution Bias in Generator-Aware RAG (authorship info shifts LLM behaviour 3–18%) — https://arxiv.org/abs/2410.12380

**7.3 Human-vs-AI text embedding geometry.** The geometric substrate under "shape": model-family text clusters
and is separable from human text in embedding space; embeddings are sensitive to human-vs-model origin.
(Findings are mixed on which is *more* homogeneous — so the naive "AI = tight blob, human = spread top" is not
settled; the robust part is **separability by origin/family**.)
- Classifying human vs. AI text (Nature Sci. Reports, 2025) — https://www.nature.com/articles/s41598-025-27377-z
- Understanding generative AI content with embedding models — https://arxiv.org/html/2408.10437
- Who Writes What: Author Roles on AI-generated Text Detection — https://arxiv.org/pdf/2502.12611

**7.4 Embedder migration (the adjacent continuity work that does NOT cover H2).** Known that swapping the
*embedder* shifts space geometry and degrades retrieval unless you re-embed the whole corpus. Our H2 is
orthogonal: swap the *author* model, hold the embedder — and re-embedding does not help, because the text
itself carries the old shape. **This is the gap the study fills.**
- LMEB: Long-horizon Memory Embedding Benchmark — https://arxiv.org/pdf/2603.12572
- Different Embedding Models, Different Spaces (the hidden cost of model upgrades) — https://medium.com/data-science-collective/different-embedding-models-different-spaces-the-hidden-cost-of-model-upgrades-899db24ad233

**7.5 Generative retrieval / self-retrieval (where retriever == author).** When one LLM owns both authoring
and retrieval, doc↔query alignment is a *designed-in feature* — the opposite end of our third-party-embedder
setup, and the reason our finding matters specifically for embedding-based memory.
- Self-Retrieval: End-to-End IR with One LLM — https://arxiv.org/pdf/2403.00801

## 8. Objectivity guard-rails (an autonomous agent self-deceives — non-negotiable)

- **Content held fixed across authors (§1)** — the whole validity rests on it. Log a check that each author's
  note/query for a fact carries the same content: an independent judge (a model NOT among the N authors) rates
  content-equivalence; drop pairs that drift. Report the drop rate.
- **Shape-distance on an axis INDEPENDENT of the retrieval embedder (§4C).** State the imperfection.
- **Report the null.** If ρ ~ 0 or CIs cross zero, that's the finding — the mira-core gradient was an
  all-Claude / small-N artifact.
- **No self-grading:** any relevance / content-equivalence judging by a model NOT among the N authors.
- **Preregister** the matrix + metric set here before running; don't cherry-pick cells or shape-axes post hoc.

## 9. What this is NOT

- Not a study of *which model writes the best notes* (that's quality, not shape) — content is held fixed.
- Not about the *embedder* being swapped (that's §7.4, solved by re-embedding) — the embedder is FIXED; the
  variable is the author.
- Not a same-model end-to-end retriever (§7.5) — the retriever is a fixed third-party embedder, deliberately.
- Not a per-turn latency study — this is an offline measurement of a geometric effect.

## 10. Deliverable

A GitHub repo (code + metrics only; no private data — facts are neutral skeletons / synthetic) + PAPER.md that
states H1/H2 (and H3 if run) verdicts with: the shape-distance↔retrieval correlation curve, the N×N heatmap,
the migration-drop number, robustness across ≥2 embedders and ≥2 shape-axes, an honest limitations section,
and a related-work section positioning against §7. Mirror the memory-router repo's structure and rigor.
