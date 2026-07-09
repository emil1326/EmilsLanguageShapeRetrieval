# Language-Shape and Retrieval

*A model that writes a note and later asks for it back seems to find it more easily than a different model — or a person — asking for the same thing. This paper tests whether that is real, and if so, what it is made of.*

**Living draft.** Current results are in §6; the decisive next experiment (a conversation-summary note task, §8.1) is not yet run. Every reported effect carries a fact-level bootstrap 95% CI (10k resamples) and a BM25 lexical control.

---

## Abstract

In a persistent memory system, notes written by one model are later retrieved through a fixed third-party embedder. We ask whether a note is retrieved more easily by a query in the *same authorial voice* — a "language-shape" effect beyond meaning and word-overlap — holding semantic content fixed and the retriever (`intfloat/multilingual-e5-small`) fixed. Across a corpus of 150 real query–passage pairs (MS MARCO), we generate the same content in many voices: a human passage, three Claude tiers each in five registers (natural plus four deliberately imposed tones), and three cross-family local models (Llama, Qwen, Gemma). We query in three matched ways — the real human query, each model's passage-derived query, and each model's **own-note recall query** (written from what it wrote) — and evaluate with a **same-content competition** in which only phrasing can break ties, always against a BM25 lexical baseline.

The result is specific, and model-dependent. When each of six models (Opus/Sonnet/Haiku/Llama/Qwen/Gemma) recalls its **own** note against five identical-content rivals, self-*picking* is near-universal — but the part that survives the lexical baseline, the genuine embedding-geometry, is **not** universal. It is pronounced in **Qwen** (residual +0.207), real in **Llama** (+0.107), and null or purely lexical in the others — including the entire **Claude family** (pooled within-Claude residual −0.009). Pooled across all six models the semantic self-recall residual is small but significant (**+0.049, CI [+0.012, +0.084]**), and it collapses to chance if queries are derived from the source passage rather than the model's own note. Two effects that *look* like shape are not: deliberately matching a note's register (formal/casual/terse/franglais) strongly aids retrieval but is **lexical** (BM25 ≥ e5); and separately, real human queries show no semantic preference for human- over AI-written notes of the same content beyond word-overlap. The bottom line: models preferentially recall their own writing, but whether that reflects genuine geometry or mere word-overlap **depends on the model** — a real semantic effect in some (Qwen, Llama), absent within the Claude tier — and all of it is measured under a paraphrase task that, we argue, structurally under-powers the phenomenon. The design was hardened through two independent adversarial audits (§6.7); the natural stronger instrument, a conversation-summary note task, is specified in §8.1.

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

### 6.3 The cross-author retrieval matrix — recall in a realistic corpus (shape-blind by construction)

The first of two complementary views. The classic grid: for each note-author (column) we build a realistic corpus — that author's 150 notes plus the 8,828 mined hard negatives — and run each query-author's (row) own natural query, recording where the target note lands. Because the note competes only against *unrelated* passages, this view measures overall findability, not shape (§6.4 isolates shape). Rows are query-authors, columns are note-authors; the diagonal is same-author on both sides. Seven authors span a human, three Claude tiers, and three model families.

**HIT@1 (e5).**

| q \ note | human | opus | sonnet | haiku | llama | qwen | gemma |
|---|---|---|---|---|---|---|---|
| **human**  | 0.887 | 0.887 | 0.880 | 0.867 | 0.840 | 0.887 | 0.867 |
| **opus**   | 0.967 | 0.967 | 0.960 | 0.960 | 0.933 | 0.960 | 0.953 |
| **sonnet** | 0.973 | 0.980 | 0.973 | 0.967 | 0.940 | 0.953 | 0.967 |
| **haiku**  | 0.933 | 0.947 | 0.933 | 0.947 | 0.933 | 0.920 | 0.933 |
| **llama**  | 0.953 | 0.953 | 0.927 | 0.927 | 0.893 | 0.907 | 0.927 |
| **qwen**   | 0.973 | 0.980 | 0.973 | 0.953 | 0.933 | 0.980 | 0.967 |
| **gemma**  | 0.927 | 0.933 | 0.920 | 0.927 | 0.900 | 0.927 | 0.907 |

**HIT@5 (e5).**

| q \ note | human | opus | sonnet | haiku | llama | qwen | gemma |
|---|---|---|---|---|---|---|---|
| **human**  | 0.980 | 0.993 | 0.967 | 0.980 | 0.947 | 0.987 | 0.967 |
| **opus**   | 0.993 | 1.000 | 1.000 | 0.993 | 0.993 | 1.000 | 1.000 |
| **sonnet** | 0.993 | 1.000 | 1.000 | 0.993 | 1.000 | 0.993 | 1.000 |
| **haiku**  | 0.987 | 0.993 | 1.000 | 0.993 | 0.993 | 1.000 | 1.000 |
| **llama**  | 0.980 | 0.993 | 0.980 | 0.980 | 0.967 | 0.980 | 0.967 |
| **qwen**   | 0.993 | 1.000 | 1.000 | 0.987 | 0.987 | 1.000 | 1.000 |
| **gemma**  | 0.980 | 0.993 | 0.987 | 0.980 | 0.960 | 0.980 | 0.980 |

**MRR (e5).**

| q \ note | human | opus | sonnet | haiku | llama | qwen | gemma |
|---|---|---|---|---|---|---|---|
| **human**  | 0.927 | 0.928 | 0.922 | 0.916 | 0.886 | 0.924 | 0.905 |
| **opus**   | 0.978 | 0.981 | 0.976 | 0.973 | 0.958 | 0.972 | 0.974 |
| **sonnet** | 0.981 | 0.990 | 0.987 | 0.980 | 0.968 | 0.973 | 0.983 |
| **haiku**  | 0.958 | 0.968 | 0.961 | 0.969 | 0.960 | 0.952 | 0.960 |
| **llama**  | 0.966 | 0.970 | 0.949 | 0.947 | 0.924 | 0.937 | 0.943 |
| **qwen**   | 0.983 | 0.988 | 0.983 | 0.969 | 0.956 | 0.986 | 0.980 |
| **gemma**  | 0.949 | 0.959 | 0.947 | 0.952 | 0.929 | 0.950 | 0.941 |

Read the grid two ways. **Down a column** (fix a note-author, vary who queries) the numbers change a lot — retrieval tracks *who wrote the query*: Sonnet, Qwen and Opus queries are strongest (rows ≈ 0.97–0.98), the human and Gemma queries weakest (≈ 0.89–0.93). **Along the diagonal** there is *no* self-bonus — a note is not preferentially found by its own author (Opus's notes: 0.967 by Opus's own query, but 0.980 by Sonnet's). The only column-level structure is that **Llama's notes are the hardest to retrieve** (it reshaped the passage most, moving its notes away from all queries). So at the level of raw recall the effect is *query-informativeness*, not author-shape: this matrix is content-matched (each query is written from the passage), so it cannot isolate shape. That is what §6.4 does.

### 6.4 Same-content competition: the shape test, cell by cell

**Why a second matrix, and why the numbers are so different from §6.3.** §6.3 measures a different task and cannot, even in principle, reveal shape. There, note-author A's note is hidden among ~9,000 *unrelated* notes; finding it is easy (≈0.9) and depends only on whether the query is on-topic — since nothing else is about that fact, *who wrote the note is irrelevant*, so there is no room for a shape effect to show. This section removes that crutch. For each fact we place the **same content written by the different authors/tones side by side** and ask which version a query ranks first: the competitors are now identical in meaning, so **the only thing that can break the tie is phrasing / voice**. That makes the task hard — self-pick hovers near the 1/k chance line, not near 1.0 — and it makes it *diagnostic*: any lift above chance, and any gap between e5 and BM25, is shape rather than topicality. (So §6.3's ~0.9 cells and §6.4's ~0.3–0.7 cells are not in tension; they answer "can you find it at all" vs "when only voice differs, do you prefer your own".)

Each cell below is the rate at which a query-author (row) ranks a note-author's (column) note #1 out of the same-content group; the **diagonal is self-pick**, chance is 1/k, and e5 is shown beside BM25 so the *diagonal-minus-lexical* — the residual shape signal — is visible directly.

**Self-recall — the full six-model competition** (each model queries from its own note; all six same-content notes compete; chance 0.167). The who-picks-whose grid on e5 (row = query-author, column = note-author):

| e5 · q \ note | opus | sonnet | haiku | llama | qwen | gemma |
|---|---|---|---|---|---|---|
| **opus**   | 0.193 | 0.153 | 0.213 | 0.140 | 0.147 | 0.153 |
| **sonnet** | 0.167 | 0.193 | 0.180 | 0.167 | 0.147 | 0.147 |
| **haiku**  | 0.093 | 0.113 | **0.407** | 0.133 | 0.147 | 0.107 |
| **llama**  | 0.093 | 0.093 | 0.147 | **0.327** | 0.127 | 0.213 |
| **qwen**   | 0.073 | 0.120 | 0.140 | 0.153 | **0.380** | 0.133 |
| **gemma**  | 0.080 | 0.127 | 0.140 | 0.180 | 0.173 | **0.300** |

Self-*picking* is near-universal — the diagonal is the row-max for five of six models (Opus is the exception, narrowly edged by Haiku's note). But whether the self-pick survives the lexical control varies sharply by model. Per-model self-recall, e5 vs BM25 (chance 0.167):

| model | e5 | BM25 | **residual (e5−BM25)** | |
|---|---|---|---|---|
| **qwen**   | 0.380 | 0.173 | **+0.207 [+0.127, +0.287]** | strong, semantic |
| **llama**  | 0.327 | 0.220 | **+0.107 [+0.013, +0.200]** | real, semantic |
| gemma  | 0.300 | 0.227 | +0.073 [−0.013, +0.160] | n.s. |
| opus   | 0.193 | 0.147 | +0.047 [−0.033, +0.127] | n.s. |
| sonnet | 0.193 | 0.153 | +0.040 [−0.033, +0.113] | n.s. |
| **haiku**  | 0.407 | 0.587 | **−0.180 [−0.280, −0.080]** | self-recalls, but *lexically* |
| **pooled** | 0.300 | 0.251 | **+0.049 [+0.012, +0.084]** | small, significant |

The semantic self-recall — a self-pick that survives word-overlap — is **not a general property of language models**. It is pronounced in **Qwen** (+0.207), real in **Llama** (+0.107), null in Gemma/Opus/Sonnet, and in **Haiku** actually *negative*: Haiku picks its own note often (0.41) but BM25 does it *better* than e5, so its self-recall is lexical, not geometric. The pooled +0.049 is significant but modest and carried by the two local models.

Splitting by family, on identical own-note-recall footing, makes it clean:

- **Cross-family** (Llama/Qwen/Gemma, chance ⅓): pooled e5 0.498, BM25 0.436, residual **+0.062 [+0.002, +0.120]** — significant, but essentially a Qwen effect (Qwen +0.227; Llama and Gemma residuals cross zero).
- **Within-Claude** (Opus/Sonnet/Haiku, chance ⅓): pooled e5 0.433, BM25 0.442, residual **−0.009 [−0.067, +0.047]** — **null**. Claude models do pick their own note above chance (Haiku 0.61, Sonnet 0.37, Opus 0.33), but not *beyond lexical overlap*. *Caveat: the three Claude natural voices are somewhat more stylistically homogeneous than the local models' (§8.2) — for reasons we can't pin down (shared generation harness, genuine family similarity, or both) — so this null may be partly an artifact of the notes being harder to tell apart; the clean evidence is the local/cross-family side.*

So the geometric self-recall effect lives on the **cross-family / specific-model** side — Qwen above all — and is **absent within the Claude family**. (With passage-derived queries instead of own-note queries the whole effect collapses to chance, confirming it is the *recall* scenario that carries it.)

**Tone alignment, Claude pooled** (formal / casual / terse / franglais; chance 0.250):

| e5 · q \ note | fml | cas | trs | fr |    | BM25 · q \ note | fml | cas | trs | fr |
|---|---|---|---|---|---|---|---|---|---|---|
| **formal**    | **0.711** | 0.149 | 0.140 | 0.000 |    | **formal**    | **0.700** | 0.193 | 0.100 | 0.007 |
| **casual**    | 0.453 | **0.369** | 0.167 | 0.011 |    | **casual**    | 0.387 | **0.336** | 0.227 | 0.051 |
| **terse**     | 0.489 | 0.240 | **0.251** | 0.020 |    | **terse**     | 0.282 | 0.224 | **0.436** | 0.058 |
| **franglais** | 0.233 | 0.049 | 0.082 | **0.636** |    | **franglais** | 0.138 | 0.073 | 0.069 | **0.720** |

Tone-matching is strong on the diagonal (formal 0.71, franglais 0.64) but it is **lexical**: BM25 meets or beats e5 on the diagonal (terse 0.436 vs 0.251; franglais 0.720 vs 0.636), so the semantic retriever *discounts* the match rather than being driven by it. Two texture details fall out of the grid: `formal` notes are a **general attractor** (their column is high even for casual/terse queries), and `franglais` is the most **self-contained** register (almost never picked by another tone's query — the 0.00–0.02 column).

**Summary of the three shape questions.**

| hypothesis | instrument | result |
|---|---|---|
| **H1 — self-recall** | 6-model same-content competition, own-note queries | self-*picking* is near-universal, but the *semantic residual* is **model-specific**: Qwen +0.207, Llama +0.107 (significant); Gemma/Opus/Sonnet null; Haiku lexical (−0.180). Pooled +0.049 (sig); **null within the Claude family** (−0.009). |
| **H2 — tone alignment** | tone-matched query vs 4 registers | strong self-pick but **lexical** — BM25 ≥ e5 (pooled residual −0.056 [−0.081, −0.031]). |
| **H3 — within-family author** | Opus/Sonnet/Haiku, same content | **null** — own-note residual −0.009; on passage-queries the diagonal sits at chance. |

The signal is in H1, but its honest form is narrow: models near-universally *pick* their own note, yet the part that survives a paraphrase-invariant embedder — the genuine geometry, not word-overlap — appears only in **some** models (Qwen most, Llama next) and **not within the Claude family**. H2 tone-matching is lexical, not geometric. And all of it is measured under a paraphrase note task that §8.1 argues under-powers the phenomenon.

**Does the semantic self-recall depend on model size?** Because the closed Claude models have no public parameter count, we put size on a real axis with a **Qwen2.5-Instruct ladder** — 0.5B / 1.5B / 3B / 7B / 14B, one family, only size varying — run through the identical same-content self-recall competition (chance 0.20):

| params | e5 self-pick | BM25 | **residual (e5−BM25)** |
|---|---|---|---|
| 0.5B | 0.467 | 0.500 | −0.033 [−0.14, +0.07] |
| 1.5B | 0.520 | 0.347 | +0.173 [+0.08, +0.27] |
| **3B** | 0.507 | 0.267 | **+0.240 [+0.15, +0.33]** |
| 7B | 0.453 | 0.393 | +0.060 [−0.03, +0.16] |
| 14B | 0.493 | 0.387 | +0.107 [+0.01, +0.20] |

Self-*picking* is **size-invariant** — every size picks its own note ~0.47–0.52, diagonal always the row-max. What varies is the **semantic** residual, and it is an **inverted-U**, not a line (e5-self vs log-params r ≈ 0): near-zero and *lexical* at 0.5B (BM25 ≥ e5), rising to a peak at **1.5–3B** (+0.17 to +0.24), then fading at 7–14B. The peak coincides with the ~4B Qwen used above (+0.207). The large-size fading loosely rhymes with the Claude null but does **not** explain it — 14B still shows a significant +0.107, so "large model" alone does not produce a null; the Claude result still needs the family/harness caveat (§8.2). Net: a genuinely distinct *semantic* own-voice is strongest around 2–4B and weaker at both extremes — not simply a decreasing function of scale. (`scripts/analysis_size.py`.)

### 6.5 Tone as a retrieval *hazard*: can a tone-matched wrong note bury the right one?

The tests above ask whether shape helps you find your *own* note. The more consequential question for a live memory is whether shape *hurts*: can a note that merely shares the query's tone, but is about the **wrong** fact, outrank the correct note written in a different tone? We put a query in tone X against a corpus of the correct note (in default tone) plus **N decoys that are other facts' notes in tone X** (wrong content, matching tone), sweep N, and compare to a tone-neutral control (decoys in default tone). The gap (control − matched, in gold HIT@1) is the tone-decoy penalty; the **hard** variant draws the N decoys from the *topically-nearest* other facts, so the semantic retriever is genuinely stressed.

| N | e5 gap (random / hard) | BM25 gap (random / hard) |
|---|---|---|
| 1  | +0.000 / +0.007 | +0.080 / +0.094 |
| 5  | +0.001 / +0.009 | +0.058 / +0.075 |
| 21 | +0.004 / +0.010 | +0.039 / +0.047 |

(e5 keeps the correct note at rank 1 for ≈0.99–1.00 of trials throughout; BM25's gold HIT@1 falls to 0.88–0.93 against tone-matched decoys vs 0.95–0.99 against neutral ones.)

**The semantic retriever is effectively immune.** Even against topically-nearest, tone-matched decoys, the correct note is retrieved >99% of the time — content wins and tone never gets to matter (the ≈+0.01 residual is a whisper, not a hazard). **The lexical retriever is mildly susceptible:** a tone-matched wrong note costs the correct one ~8–10 percentage points, and — notably — this does **not compound** with more decoys (a single matched decoy does the damage, then it plateaus). So tone-matching acts as a **lexical false-positive** — shared surface words (e.g. franglais tokens matching a franglais query) — which a keyword retriever partly falls for and a paraphrase-invariant embedder discards.

*Was the test actually hard for e5?* Yes — the hard decoys are genuinely close, not off-topic freebies: the nearest tone-matched decoy sits at e5 cosine **0.819** to the query versus **0.909** for the correct note (margin ≈ 0.090), with **12.6%** of trials inside a 0.05 margin, **3.7%** inside 0.02, and **1.0%** where a decoy is *more* query-similar than the gold — which is essentially the whole of e5's ~1% miss. So the immunity is real robustness, precisely stated: content similarity (query↔gold) reliably exceeds topic-plus-tone similarity (query↔decoy) by a true margin, and the tone match only overturns the outcome in the ~1% of near-content-ties. It is not that e5 "ignores" tone — it is that content dominates tone by ~0.09 cosine here, so tone rarely gets to be decisive. (`scripts/interference_margins.py`.)

Practical read for a memory-system builder: a **semantic** retriever is robust to voice/tone drift across model versions, whereas a **keyword or hybrid** retriever carries a small but real risk of surfacing tone-matched-but-wrong notes. (`scripts/analysis_interference.py`.)

### 6.6 What it means

Pulling the threads together:

- **Models near-universally recall their own writing** — self-pick is the row-max for five of six models — so the phenomenon that started this study is real at the behavioural level, not an artifact.
- **But "genuine shape" (beyond word-overlap) is model-specific, not a law of language models.** It is pronounced in Qwen, real in Llama, and absent or purely lexical elsewhere — including the whole Claude family, where self-recall is either at chance (Opus/Sonnet) or lexical (Haiku). So the effect the original observation reached for exists, but it is a property of *particular* models rather than of models in general, and it did not reproduce within the family the observation came from.
- **Deliberate style-matching and human-vs-AI authorship are not geometric** (§6.4 tones, §6.2): they move a lexical retriever, and e5 sees past them.
- **Shape can also *interfere*, but only lexically** (§6.5): a tone-matched *wrong* note buries the correct one by ~8–10pp under BM25 and by essentially nothing under e5. So the practical risk that voice/tone drift surfaces the wrong memory is a keyword-retrieval problem, not a semantic-embedder one.
- Every place the geometric effect *does* appear is the self-recall case — the model's own compressed framing of what it wrote — which is exactly where a paraphrase task least suppresses shape, pointing straight at the design limit in §8.1.

For a memory-system builder today: coupling a memory to one model's voice may carry a small self-recall advantage *for some base models* (notably Qwen), no reliable advantage for others, and no penalty for using AI-written notes under a paraphrase-invariant embedder. Whether the effect is larger and more general under realistic memory formation (summaries, not paraphrases) is the open question §8.1 exists to answer.

### 6.7 A note on method evolution and audits

The instrument in §5–6 is the product of two independent adversarial audits, recorded in full in [`../docs/decisions/`](../docs/decisions/). The first (`0002`) caught a distractor-pool contamination and a language confound in an early pilot and moved the design to a self-distraction corpus with a mandatory BM25 residual. The second (`0003`, by a stronger held-out model) showed that an intermediate "the shape is an illusion" reading rested on an additive residual whose sign is not scale-invariant (it flips on the preregistered log-odds link) and on a query probe the study had itself shown to be degenerate; it prescribed the same-content competition with own-note queries used here. We report this because the corrections are load-bearing and the audit trail is part of the evidence, not to catalogue every intermediate number — those live in git history and the decision records.

### 6.8 Summarization (dataset #1): the decisive stronger instrument — and a reframing

**Why.** §8.1 names the primary limitation: the #0 note task is a *paraphrase* of a 1–3 sentence answer, which leaves a model almost no room to impose a compression voice. Dataset #1 fixes it. Sources are **150 StackExchange answer threads** (`AnswerSumm`, spanning **28 communities** — cooking, aviation, sci-fi, travel, English-usage… so the source register is *varied*, not uniformly formal), each ~700 words, compressed to a ~50-word note — **~8–15×** vs #0's ~1×. Two arms per author (`0004` Part 6): **free** (summarize the source in your own voice — realistic, carries content-selection) and **ctrl** (write up a *shared*, neutrally-extracted key-point list — content fixed, voice free). Local cross-family trio first (gemma-2B / llama-3B / qwen3.5-4B), fixed retriever + BM25 control as always.

**The result reframes the study.** Under real compression, self-*picking* jumps sharply — and, decisively, **both** the semantic (e5) *and* the lexical (BM25) scorer see it (chance = 0.333):

| setting | e5 self-pick | BM25 self-pick | residual (e5−BM25) |
|---|---|---|---|
| #0 paraphrase (baseline) | 0.498 | 0.43 | +0.069 |
| **#1 summ. — free** | **0.751** | **0.707** | +0.044 (n.s.) |
| **#1 summ. — ctrl** | **0.736** | **0.704** | +0.031 (n.s.) |

A model finds its *own* summary among identical-content rivals **~0.72–0.75 of the time — more than double chance — under both scorers.** That is a large, robust authorial fingerprint. The **content-controlled** arm (0.736) shows it is not an artifact of which facts each model kept: with content fixed, self-pick is essentially unchanged, and an entity/number overlap check (free 0.234 vs ctrl 0.289) confirms selection differences are modest.

**A methodological correction.** Our earlier headline metric — the residual `e5 − BM25` — is the wrong lens for *"is there shape."* It reports only the sliver e5 catches *beyond* word-overlap, and by subtracting BM25 it discards the very signal (~0.72) that matters. When **both** a meaning-scorer and a word-scorer independently show the same self-pick bias, that is *robust* evidence of a real fingerprint — a bias only one saw would be the anomaly. So the honest reading of dataset #1 is **not** "no shape" (the null residual) but **"a strong authorial fingerprint that lives predominantly in the lexicon"** — word choice, phrasing, what is kept — which a paraphrase-invariant embedder is *built* to discount, which is exactly why the residual stays flat. This does not overturn the earlier arms; it re-frames them: the **residual** measures the narrow paraphrase-invariant slice (small in both tasks), while the **self-pick rate** measures the full fingerprint (small under paraphrase ≈0.50, large under summarization ≈0.72). We now lead with the self-pick rates.

**In progress:** the qwen2.5 size ladder (0.5–14B) and the Claude tier (haiku/sonnet/opus) on this dataset; the tone conditions and a second-family ladder are candidate follow-ups.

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

**Update — this experiment has now been run (§6.8, dataset #1).** It confirms the paraphrase task under-counted: self-pick roughly *doubles* under real compression (~0.50 → ~0.72). But the gain is **lexical** — both retrievers rise together and the semantic residual stays flat — which reframes the result rather than confirming the "hidden geometry" hope: the authorial fingerprint is large but lives in the words, not in paraphrase-invariant meaning. See §6.8.

### 8.2 Other threats

- **Single small embedder.** All semantic results use `e5-small`; a second embedder (`nomic-embed-text`) is available locally for a robustness pass and is not yet run. A larger paraphrase-invariant model could show more or less residual shape.
- **Absolute difficulty.** Our corpus (≤ ~12k passages with mined hard negatives) is smaller than full-scale MS MARCO, so absolute HIT is high; the *contrasts* (residuals, self-pick vs chance) carry the claims, and they are computed on same-baseline competitions.
- **Borderline significance.** The self-recall residual (+0.062) has a CI lower bound of +0.002 — significant but fragile; it warrants replication, ideally under §8.1's stronger instrument.
- **Cross-family shape divergence was modest.** Some local models rewrote near-verbatim, weakening Test 1's competition; stronger or more diverse local authors would sharpen it.
- **Human anchor is a single distribution.** MS MARCO queries are real but anonymous; there is no single identified human whose *own* voice is matched to notes — the user's-own-voice case (a person's queries against notes deliberately written in that person's style) remains directly untested and is the natural companion to §8.1.
- **Generation is not bit-deterministic.** The committed corpus is the reproducibility anchor; results reproduce from the *data*, not by re-running generation.
- **The within-Claude null may be confounded by Claude-voice homogeneity — cause unresolved.** Stylometry (surface features, independent of e5) shows the three Claude natural voices sit ~17% closer together than the three local models' for the same fact (within-Claude default style-distance 7.09 vs within-local 8.52). We do **not** know why. It could be the shared Claude Code generation harness (a common system prompt the local Ollama models never see); it could be that Opus/Sonnet/Haiku genuinely write more alike as one family; it could be both — and we cannot separate these without raw-API Claude, which the subscription does not provide. Whatever the cause, this homogeneity is a real confound *for the null specifically*: notes that are harder to tell apart handicap a self-recall test on them. The consequence is asymmetric and worth stating plainly: the **positive** result (semantic self-recall in Qwen and Llama) is measured on the local models and does not depend on this at all, whereas "**absent within Claude**" should be read as "absent *or* suppressed by whatever makes the Claude voices cluster." A raw-API Claude replication would resolve both the cause and the null. (`scripts/stylometry.py`.)
- **Migration cost (H4) not yet measured.** The continuity number — re-authoring a note with a different model and measuring the retrieval drop under a fixed query — is a clean follow-up once §8.1's corpus exists.

## 9. Reproducing

Results reproduce from the **committed corpus** (generation is not bit-deterministic; the data is the anchor). Retriever: `intfloat/multilingual-e5-small`, CPU, offline. All intervals are seeded fact-level bootstraps (10k).

**Data** (`corpus/public/`): `passages.jsonl` (150 MS MARCO query + human passage pairs); `notes.jsonl` / `queries.jsonl` (Opus/Sonnet/Haiku notes & queries × {default, formal, casual, terse, franglais}); `local_notes.jsonl` / `local_queries.jsonl` / `local_recall.jsonl` (Llama-3.2-3B, Qwen-3.5-4B, Gemma-4-e2b — notes, passage-queries, own-note recall queries); `distractors.jsonl` + `hard_negatives.jsonl` (3,005 random + 8,828 e5-mined query-competitive).

**Scripts** (`scripts/`): `analysis_quartet.py` → §6.4 (the current result); `retrieval_matrix.py` → §6.3; `retrieval_public.py` → §6.2; `gen_local.py` → cross-family generation via Ollama (loads exactly one model at a time). Outputs in `results/*.json`.

**Audit trail:** `docs/decisions/0002` and `docs/decisions/0003` (with reproduction scripts).

**Current finding, one command:** `python scripts/analysis_quartet.py` (CPU, ~2 min) prints Tests 1–3 with paired residuals and writes `results/analysis_quartet.json`.

---

*Changelog.* `1.0-summarization` (2026-07-09) — dataset #1 (§6.8): AnswerSumm summarization (28 SE communities, ~8-15x compression), dual-arm free/ctrl. Self-pick JUMPS to ~0.72-0.75 (vs #0's ~0.50) under BOTH e5 and BM25 → a large authorial fingerprint. KEY REFRAME (Emil): the residual e5-BM25 was the wrong lens — both scorers agreeing = real shape; the fingerprint is large but LEXICAL (residual stays flat because e5 discounts word-choice). Now lead with raw self-pick rates. §8.1 updated (primary limitation addressed). Size ladder + Claude tier in progress. `scripts/gen_engine.py`, `scripts/analysis_answersumm.py`.  `0.9-size-ladder` (2026-07-08) — §6.4: pulled a Qwen2.5-Instruct size ladder (0.5B/1.5B/3B/7B/14B) and ran the same-content self-recall competition. Self-picking size-invariant; the SEMANTIC residual is an inverted-U — lexical at 0.5B, peaks +0.24 at 3B, fades to +0.11 at 14B (no monotonic size law). 14B still positive, so the Claude null isn't purely a size effect. `scripts/analysis_size.py`.  `0.8-interference` (2026-07-07) — new arm (§6.5, Emil): tone as a retrieval HAZARD — a tone-matched WRONG note vs the correct note in another tone, swept over N distractors, random + topically-hard. e5 immune (>99% correct even vs hard tone-matched decoys); BM25 mildly fooled (~8–10pp, non-compounding). Tone interference is lexical, not semantic. Also stylometry/harness caveat (§8.2) on the within-Claude null. `scripts/analysis_interference.py`, `scripts/stylometry.py`.  `0.7-full-selfrecall` (2026-07-07) — generated Claude own-note recall queries (audit-parity with local models) and ran the complete 6-model self-recall competition. Key refinement: self-*picking* is near-universal but the semantic residual is MODEL-SPECIFIC (Qwen +0.207, Llama +0.107; null/lexical for Gemma/Opus/Sonnet/Haiku; pooled +0.049; null within-Claude). §6.4 rewritten with the full 6×6 matrix + per-model table; Abstract/§6.5 updated. `scripts/analysis_selfrecall.py`.  `0.6.1-matrices` (2026-07-07) — §6.3 replaced with the full 7-author cross-author retrieval matrix in three metrics (HIT@1/HIT@5/MRR); §6.4 replaced with the full same-content competition grids (cross-family, tones, within-Claude) shown in e5 AND BM25 side by side, cell = who-picks-whose-note, plus the residual summary. `scripts/matrix_full.py`, `results/matrices.md`.  `0.6` (2026-07-07) — full professional rewrite: single clean narrative leading with the same-content self-recall finding; audit history compressed to §6.6; the retracted "illusion" reading removed from the body (recorded in `docs/decisions/0003`); §5 rewritten to the method actually run (MS MARCO corpus, cross-family models, imposed tones, own-note queries, same-content competition); §8 leads with the paraphrase-vs-summary limitation. Prior per-arm changelog and intermediate numbers are preserved in git history and the decision records.
