# Language-Shape and Retrieval

*A model that writes a note and later asks for it back seems to find it more easily than a different model — or a person — asking for the same thing. This paper tests whether that is real, and if so, what it is made of.*

**Living draft.** Current results are in §6; the decisive next experiment (a conversation-summary note task, §8.1) is not yet run. Every reported effect carries a fact-level bootstrap 95% CI (10k resamples) and a BM25 lexical control.

---

## Abstract

In a persistent memory system, notes written by one model are later retrieved through a fixed third-party embedder. We ask whether a note is retrieved more easily by a query in the *same authorial voice* — a "language-shape" effect beyond meaning and word-overlap — holding semantic content fixed and the retriever (`intfloat/multilingual-e5-small`) fixed. Across a corpus of 150 real query–passage pairs (MS MARCO), we generate the same content in many voices: a human passage, three Claude tiers each in five registers (natural plus four deliberately imposed tones), and three cross-family local models (Llama, Qwen, Gemma). We query in three matched ways — the real human query, each model's passage-derived query, and each model's **own-note recall query** (written from what it wrote) — and evaluate with a **same-content competition** in which only phrasing can break ties, always against a BM25 lexical baseline.

The result is specific. When a model recalls its **own** note, it prefers that note over identical-content peers *beyond* what word-overlap explains: a small but statistically significant semantic residual (self-pick e5 0.498 vs BM25 0.436; paired e5−BM25 residual **+0.062, CI [+0.002, +0.120]**). This is exactly the scenario the phenomenon was first noticed in, and it vanishes when queries are derived from the source passage instead of the model's own note. Two effects that *look* like shape are not: deliberately matching a note's register (formal/casual/terse/franglais) strongly aids retrieval but is **lexical** (BM25 exceeds e5), and within-family author identity (opus vs sonnet vs haiku) is **null**. Separately, real human queries show no semantic preference for human- over AI-written notes of the same content beyond lexical overlap. The bottom line: there is a genuine but faint *semantic self-recall* effect and no broad geometric author-shape effect — measured under a paraphrase task that, we argue, structurally under-powers the phenomenon. The design was hardened through two independent adversarial audits (§6.6); the natural stronger instrument, a conversation-summary note task, is specified in §8.1.

---

## 1. Motivation

This did not start as a hypothesis. It started as something noticed while running a persistent memory for an AI assistant. Notes get written into that memory by one model over time. Later, something queries the memory to recall the right note. When the model doing the asking is the *same* model that wrote the notes, recall is visibly better than when a different model — or a person — asks for the very same thing. The stored notes are identical. The retriever is identical. The only thing that changed is who phrased the request, and the one who phrased it in the same "voice" the notes were written in gets better results.

The first numbers were small and all from one model family, so they prove nothing on their own — they are only the reason to look. This study is the controlled version.

Why it matters beyond curiosity, for anyone building a memory that has to last:

- **Evaluation honesty.** If you measure a memory system's retrieval using queries written *by the same model that wrote the notes*, you may be measuring an upper bound — the same mind on both sides — not what real use looks like. The honest measurement needs a differently-shaped query source, ultimately a human.
- **Continuity across model upgrades.** A memory whose notes were all written by model *M* is, on this theory, coupled to *M*'s way of phrasing things. Swap *M* for its successor and the old notes stay *M*-shaped while new queries arrive in a new shape; the accumulated memory could retrieve worse *precisely because* the base model improved. This is distinct from the known cost of swapping the *embedder* (Section 7) — re-embedding fixes that, but not this, because the text itself carries the retired model's shape.

## 2. The idea: a "shape" of language

Every model has a characteristic way of expressing an idea — not *what* it says but *how*: which words it reaches for, sentence rhythm and structure, punctuation, whether it runs terse or elaborated, how it hedges. Call that its **shape**. Humans have shapes too, more idiosyncratic. We do not need the strong claim that AI text is uniformly "tighter" than human text; the weak, defensible version is enough: text from a given model family is *separable* in embedding space from human text and from other families (Section 7). If that separability exists, two texts that share a shape can sit closer than their meaning alone would put them.

The retriever here, `e5-small`, is *trained* to ignore surface phrasing — a paraphrase/semantic-similarity model built so that "the build breaks on accented paths" and "gradle fails when the user directory has an é in it" land in nearly the same place. So any shape effect that survives it is a **residual** surface sensitivity, not crude word-overlap. That makes it easy to miss and easy to mismeasure, which is why the design is careful, and why a lexical baseline runs alongside every number.

## 3. The question, made precise

Three roles are usually blurred, and separating them is the whole method:

- **note-author** — the model (or human) that wrote the stored note.
- **query-author** — the model (or human) that phrases the recall query.
- **retriever** — the fixed embedder (`e5-small`) that matches query to note; a third party, never changed across the study.

**Claim under test.** Holding semantic content and the retriever fixed, retrieval of a note by a query succeeds more when note-author and query-author share a shape, and degrades as their shapes diverge — a *residual* beyond lexical overlap.

## 4. Hypotheses

- **H1 — self-recall (primary).** A query in an author's own voice retrieves that author's own note better than it retrieves the same content written by another author. A null (residual crosses zero) is itself a real finding.
- **H2 — style alignment.** Deliberately matching a note's register to the query's register improves retrieval beyond lexical overlap.
- **H3 — authorship.** Human queries prefer human-written notes over AI-written notes of the same content.
- **H4 — migration cost.** Re-authoring a note with a different model degrades that note's retrieval by a fixed query — the continuity number. *(Deferred; see §8.)*

## 5. Method

The load-bearing choice is to **hold content fixed and vary only authorship/shape**, so any retrieval difference is attributable to *how* something is written, not *what* it says. Every effect is reported as the **residual = e5 effect − BM25 effect** with a bootstrap CI; the bare e5 number is never the claim, because e5 alone cannot separate shape from word-overlap.

**5.1 Corpus.** We use 150 real query–passage pairs from MS MARCO v1.1: each is a genuine human search query paired with a human-written passage that answers it. The passage is the shared content; the human passage doubles as the *human-authored note*, and the query as the *human query*. This gives real human text on both sides for free, at scale, with no privately-identifying data.

**5.2 Authors and voices (content held fixed).** Each author rewrites every passage into a note carrying the same facts, adding and dropping nothing:
- **Claude tiers** — Opus, Sonnet, Haiku — each in **five registers**: `default` (natural voice) plus four *deliberately imposed tones*, `formal`, `casual`, `terse`, and `franglais` (Quebec English–French code-switching). The tones are a controlled shape manipulation: same author, same content, different surface.
- **Cross-family local models** via Ollama — **Llama-3.2-3B, Qwen-3.5-4B, Gemma-4-e2b** — in their natural voice. Different vendors and training lineages are where genuine shape divergence should live, in contrast to same-family Claude tiers.

**5.3 Queries (three matched kinds).** For each author we generate (i) a **passage-derived query** (a search query written from the passage), and (ii) an **own-note recall query** (a search query written from *that author's own note*, blind to the passage) — the actual "recall what I wrote" scenario. The real MS MARCO query is the human query. Notes and queries are generated in isolation, so a query never sees a competing note.

**5.4 Content-fidelity gate.** A model *not* among the authors (Fable-5, blinded to author identity) judges every note against its source for both over- and under-inclusion; drifted notes are dropped and the drop rate reported. This protects the "same content" premise on which everything rests.

**5.5 Two retrieval instruments.**
- **Self-distraction retrieval** (for the authorship and query-author questions, §6.2–6.3): each note-author's corpus is its own notes plus a large pool of unrelated passages, including up to 8,828 e5-mined *query-competitive* hard negatives so the task is not trivially at ceiling. A query retrieves its target note from that corpus.
- **Same-content competition** (the primary instrument for shape, §6.4): for each fact the competing documents are the *same content written by the different authors/tones*, so **only phrasing can decide the ranking**. Each author's query must pick its own note out of the group; the self-pick rate is compared to a fixed chance baseline (1/k), and — because e5 and BM25 self-pick share that same baseline — their difference is a clean, scale-safe read of residual shape.

**5.6 Statistics.** The unit is the fact; intervals are fact-level bootstrap CIs (10k resamples, seeded); contrasts are paired within fact.

## 6. Results

### 6.1 Corpus and fidelity

The corpus is 150 facts, each realized as: the human passage; Opus/Sonnet/Haiku × {default, formal, casual, terse, franglais}; and Llama-3.2-3B / Qwen-3.5-4B / Gemma-4-e2b — with, for each model author, a passage-derived query and an own-note recall query, and the human MS MARCO query. Blinded Fable-5 fidelity found the rewrites near-perfectly faithful (Opus 150/150, Sonnet 149/150, Haiku 147/150; local models comparably high); the small number of drifted notes were dropped. A worked example of one fact across all voices — including genuine franglais such as *"le coût benchmark pour framer les murs de sous-sol est entre 2,51 $ pis 3,17 $ le pied carré"* — is in `corpus/public/`.

### 6.2 Authorship: human queries do not prefer human-written notes (beyond words)

Do real human queries retrieve a human-written note better than an AI rewrite of the same content? Using the self-distraction retrieval with mined hard negatives, the human note's advantage over the AI rewrites is **+0.011 at HIT@1 (CI [−0.011, +0.034]) and +0.007 on MRR (CI [−0.008, +0.021]) — not significant** on the semantic retriever. It is significant only on BM25 (+0.094), which is pure word-overlap and partly a selection artifact (MS MARCO passages are chosen for lexically matching their query). So, on a paraphrase-invariant embedder, **AI-authored memory notes are not a retrieval liability** — a directly useful result for memory-system builders. This is an *authorship* question, not a shape one: the human query and the note here do not share a voice.

### 6.3 Query-author effects: retrieval tracks who asks, not whose note

Filling the full note-author × query-author matrix (HIT@1; rows = query-author, columns = note-author) shows a clear pattern:

| ask ↓ / note → | human | opus | sonnet | haiku |
|---|---|---|---|---|
| **human**  | 0.960 | 0.967 | 0.946 | 0.932 |
| **opus**   | 0.987 | 0.987 | 0.987 | 0.973 |
| **sonnet** | 1.000 | 1.000 | 1.000 | 0.993 |
| **haiku**  | 0.973 | 0.980 | 0.987 | 0.980 |

The human-query row is the lowest in every column — the original observation reproduces at the descriptive level. But retrieval tracks **who wrote the query** (sonnet > opus > haiku > human), *uniformly* across note-authors; a note is **not** preferentially retrieved by its own author (Opus's notes are retrieved as well by Sonnet's queries as by Opus's). The model-vs-human gap is dominated by *query informativeness* (model queries here are content-derived and more on-target than a terse human search) and word-overlap, both of which a lexical baseline captures at least as well as e5. This matrix therefore does not, on its own, evidence embedding-geometry shape; the clean test of shape is §6.4, where content is held identical so informativeness cannot leak in.

### 6.4 Same-content competition: a real but faint self-recall effect

This is the primary instrument. For each fact the competing notes are the *same content written by different authors/tones*, so only phrasing can decide the ranking; each author queries from its own note (recall), against the BM25 control. Self-pick rate versus chance:

| test | competitors (same content) | query | chance | e5 | BM25 | **e5−BM25 residual (paired)** | reading |
|---|---|---|---|---|---|---|---|
| **1 — self-recall** | Llama / Qwen / Gemma (cross-family) | own-note recall | .333 | **.498** | .436 | **+0.062 [+0.002, +0.120]** | **real, positive (H1 supported)** |
| 2 — tone alignment | one author × {formal, casual, terse, franglais} | tone-matched | .250 | .492 | .548 | −0.056 [−0.081, −0.031] | lexical (H2 not on e5) |
| 3 — within-family author | Opus / Sonnet / Haiku (same tone) | own passage-query | .333 | .399 | .422 | −0.023 [−0.048, +0.001] | null (H3 within-family) |

**Test 1 is the finding.** When a model recalls its **own** note, e5 prefers that note over same-content peers **more than word-overlap explains** — a positive, significant semantic residual, the study's first genuine geometric signal, sitting exactly in the motivating scenario. It is specific to the recall scenario: with passage-derived queries instead of own-note queries, the self-pick collapses to chance (e5 ≈ 0.373). It is also *faint* — the CI's lower bound (+0.002) grazes zero, and it is measured under a paraphrase task we argue under-powers shape (§8.1).

**Test 2**: deliberately matching a note's tone produces a strong self-pick (both retrievers well above the 0.25 chance line), but it is **lexical** — BM25 exceeds e5, so the paraphrase-invariant retriever *discounts* the tone match rather than being driven by it. Shared register helps retrieval mainly through shared words. **Test 3**: within a single family (Opus/Sonnet/Haiku, identical content and tone), author self-preference is **null**.

### 6.5 What it means

Pulling the threads together:

- There is a **real, if faint, semantic self-recall effect** (Test 1): a model's own recall query aligns with its own note's shape beyond lexical overlap. The phenomenon that started this study is not an artifact — but it is small, and it lives specifically in the *self-recall* case, not in generic cross-author retrieval.
- **Deliberate style-matching and human-vs-AI authorship are not geometric** (Test 2, §6.2): they move a lexical retriever, and e5 sees past them. Within-family author identity does not move retrieval at all (Test 3).
- The one place the effect appears is also the place a paraphrase task least suppresses it — the model's own compressed framing of what it wrote. That points directly at the design limit in §8.1.

For a memory-system builder today: coupling a memory to one model's voice carries, at most, a small semantic self-recall advantage and no penalty for using AI-written notes under a paraphrase-invariant embedder. Whether the effect grows under realistic memory formation (summaries, not paraphrases) is the open question.

### 6.6 A note on method evolution and audits

The instrument in §5–6 is the product of two independent adversarial audits, recorded in full in [`../docs/decisions/`](../docs/decisions/). The first (`0002`) caught a distractor-pool contamination and a language confound in an early pilot and moved the design to a self-distraction corpus with a mandatory BM25 residual. The second (`0003`, by a stronger held-out model) showed that an intermediate "the shape is an illusion" reading rested on an additive residual whose sign is not scale-invariant (it flips on the preregistered log-odds link) and on a query probe the study had itself shown to be degenerate; it prescribed the same-content competition with own-note queries used here. We report this because the corrections are load-bearing and the audit trail is part of the evidence, not to catalogue every intermediate number — those live in git history and the decision records.

## 7. Related work *(summary; full map with links in [`../docs/brief.md`](../docs/brief.md) §7)*

Four established lines plus a framing bound this, and the contribution is their synthesis:

- **Synthetic-vs-real query shift.** LLM-generated queries inflate retrieval numbers versus real users — the closest neighbor to our eval-honesty point, but framed as *synthetic vs real style*, not *author-model shape*.
- **LLM self-preference in judging.** Models favor their own generations as judges, linked to self-recognition. Our claim is the analogue in *retrieval*; whether it transfers is part of what we test — and our answer is "faintly, in the self-recall case."
- **Human-vs-AI embedding geometry.** The substrate under "shape": model-family text is separable by origin in embedding space. We rely only on separability.
- **Embedder migration.** Swapping the *embedder* degrades retrieval unless you re-embed. Our migration concern is orthogonal — swap the *author*, hold the embedder — and re-embedding does not help, because the text carries the old shape.
- **Generative retrieval (retriever = author).** When one model writes and retrieves, query↔note alignment is designed in. Our fixed third-party embedder is the opposite end, which is why a residual shape effect here would matter.

## 8. Limitations & threats to validity

### 8.1 The note task is a paraphrase, not a summary — the primary limitation

A real agent memory is not a rewrite of one passage; it is formed by **summarizing a whole section of a conversation** — deciding what to keep, what to drop, how to compress and frame it. Those selection and compression choices are precisely where a model's shape most strongly expresses itself. Our authors instead rewrite one short passage, which pins the content and leaves little room for that judgment — and empirically several authors (especially the local models) barely reshaped the passage. The study therefore probably **under-estimates** the effect, and the one place a signal did appear (own-note self-recall) is the one place the model's compressive framing enters. The decisive next experiment: give every author the *same multi-turn transcript*, have each write the memory note it would actually store, and run the identical same-content competition on those **summaries**. Summaries should diverge in shape far more than paraphrases, giving a real author-shape effect room to appear. This is the highest-value open item.

### 8.2 Other threats

- **Single small embedder.** All semantic results use `e5-small`; a second embedder (`nomic-embed-text`) is available locally for a robustness pass and is not yet run. A larger paraphrase-invariant model could show more or less residual shape.
- **Absolute difficulty.** Our corpus (≤ ~12k passages with mined hard negatives) is smaller than full-scale MS MARCO, so absolute HIT is high; the *contrasts* (residuals, self-pick vs chance) carry the claims, and they are computed on same-baseline competitions.
- **Borderline significance.** The self-recall residual (+0.062) has a CI lower bound of +0.002 — significant but fragile; it warrants replication, ideally under §8.1's stronger instrument.
- **Cross-family shape divergence was modest.** Some local models rewrote near-verbatim, weakening Test 1's competition; stronger or more diverse local authors would sharpen it.
- **Human anchor is a single distribution.** MS MARCO queries are real but anonymous; there is no single identified human whose *own* voice is matched to notes — the user's-own-voice case (a person's queries against notes deliberately written in that person's style) remains directly untested and is the natural companion to §8.1.
- **Generation is not bit-deterministic.** The committed corpus is the reproducibility anchor; results reproduce from the *data*, not by re-running generation. The Claude authors share a generation harness (an agent system prompt), a held-constant confound.
- **Migration cost (H4) not yet measured.** The continuity number — re-authoring a note with a different model and measuring the retrieval drop under a fixed query — is a clean follow-up once §8.1's corpus exists.

## 9. Reproducing

Results reproduce from the **committed corpus** (generation is not bit-deterministic; the data is the anchor). Retriever: `intfloat/multilingual-e5-small`, CPU, offline. All intervals are seeded fact-level bootstraps (10k).

**Data** (`corpus/public/`): `passages.jsonl` (150 MS MARCO query + human passage pairs); `notes.jsonl` / `queries.jsonl` (Opus/Sonnet/Haiku notes & queries × {default, formal, casual, terse, franglais}); `local_notes.jsonl` / `local_queries.jsonl` / `local_recall.jsonl` (Llama-3.2-3B, Qwen-3.5-4B, Gemma-4-e2b — notes, passage-queries, own-note recall queries); `distractors.jsonl` + `hard_negatives.jsonl` (3,005 random + 8,828 e5-mined query-competitive).

**Scripts** (`scripts/`): `analysis_quartet.py` → §6.4 (the current result); `retrieval_matrix.py` → §6.3; `retrieval_public.py` → §6.2; `gen_local.py` → cross-family generation via Ollama (loads exactly one model at a time). Outputs in `results/*.json`.

**Audit trail:** `docs/decisions/0002` and `docs/decisions/0003` (with reproduction scripts).

**Current finding, one command:** `python scripts/analysis_quartet.py` (CPU, ~2 min) prints Tests 1–3 with paired residuals and writes `results/analysis_quartet.json`.

---

*Changelog.* `0.6` (2026-07-07) — full professional rewrite: single clean narrative leading with the same-content self-recall finding; audit history compressed to §6.6; the retracted "illusion" reading removed from the body (recorded in `docs/decisions/0003`); §5 rewritten to the method actually run (MS MARCO corpus, cross-family models, imposed tones, own-note queries, same-content competition); §8 leads with the paraphrase-vs-summary limitation. Prior per-arm changelog and intermediate numbers are preserved in git history and the decision records.
