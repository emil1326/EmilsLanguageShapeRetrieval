# Language-Shape and Retrieval

*A model that writes a note and later asks for it back seems to find it more easily than a different model — or a person — asking for the same thing. This paper tests whether that is real, and if so, what it is made of.*

**Living draft.** Two note tasks run through one engine on an identical metric set, presented **side by side** (§6) and put in relation (§6.0): a **paraphrase** of a one-sentence answer (#0, MS MARCO, ~1× compression) and a **summarization** of a ~700-word thread (#1, AnswerSumm, ~11× compression) — the realistic memory-formation case. Headline: under real compression a model finds its own note far more often (self-pick ~0.5 → ~0.7, and the diagonal is the row-max for **all six** models) — but the gain is **lexical**. Both a meaning scorer (e5) and a word scorer (BM25) rise together, the paraphrase-invariant residual is null for every model, and Qwen's one genuine semantic edge under paraphrase (+0.207) **vanishes** under compression (+0.000). Every number is an append-only ledger row (`results/**/metrics.jsonl`) with a fact-level 10k-bootstrap CI and a BM25 control; a full reconciliation of every prior number is in [`../results/reconciliation.md`](../results/reconciliation.md) (§6.6).

---

## Abstract

In a persistent memory system, notes written by one model are later retrieved through a fixed third-party embedder. We ask whether a note is retrieved more easily by a query in the *same authorial voice* — a "language-shape" effect beyond meaning and word-overlap — holding semantic content fixed and the retriever (`intfloat/multilingual-e5-small`) fixed. We test this on **two note tasks**: a **paraphrase** of a one-sentence MS MARCO answer (dataset #0, ~1× compression) and a **summarization** of a ~700-word StackExchange answer thread (dataset #1, AnswerSumm — 28 communities, ~11× compression), the realistic memory-formation case. In each, the same content is written by many authors — three Claude tiers (Opus/Sonnet/Haiku) in five registers, three cross-family local models (Llama/Qwen/Gemma), a Qwen2.5 size ladder, and a human reference — and each author recalls its **own note** against identical-content rivals, so only phrasing can break ties, always beside a BM25 lexical baseline.

The result is the **contrast between the two tasks**. Under **paraphrase**, self-pick is weak (~0.19–0.41) and the part that survives the lexical baseline — genuine embedding-geometry — is **model-specific**: real in Qwen (residual **+0.207**) and Llama (+0.107), null within the Claude tier (−0.009). Under **summarization**, self-pick is **strong and near-universal** (0.36–0.68; the diagonal is the row-max for all six models) — but it is **entirely lexical**: the semantic residual is null for *every* model (pooled **0.000**), and Qwen's paraphrase-era semantic edge collapses (+0.207 → **+0.000**). So real compression makes a model's own writing far more self-identifiable, but through *word choice and what it keeps*, not paraphrase-invariant meaning — exactly what the embedder is built to discount. The same pattern holds across every other metric, computed identically on both tasks: register-matching and human-vs-AI authorship aid retrieval **lexically** in both; the within-Claude null reproduces in both; a blinded fidelity gate shows the local models drift on ~¼ of their summaries (a caveat we *enforce*, §6.0). Two honest bounds: each recall query is written *from the note it must find*, so part of self-pick is note→query derivation, not voice; and the design and every number were hardened by three adversarial audits and a full reconciliation (§6.6).

---

## 1. Motivation

This did not start as a hypothesis. It started as something noticed while running a persistent memory for an AI assistant. Notes get written into that memory by one model over time. Later, something queries the memory to recall the right note. When the model doing the asking is the *same* model that wrote the notes, recall is visibly better than when a different model — or a person — asks for the very same thing. The stored notes are identical. The retriever is identical. The only thing that changed is who phrased the request, and the one who phrased it in the same "voice" the notes were written in gets better results.

The first numbers were small and all from one model family, so they prove nothing on their own — they are only the reason to look. This study is the controlled version.

Why it matters beyond curiosity, for anyone building a memory that has to last:

- **Evaluation honesty.** If you measure a memory system's retrieval using queries written *by the same model that wrote the notes*, you may be measuring an upper bound — the same mind on both sides — not what real use looks like. The honest measurement needs a differently-shaped query source, ultimately a human.
- **Continuity across model upgrades.** A memory whose notes were all written by model *M* is, on this theory, coupled to *M*'s way of phrasing things. Swap *M* for its successor and the old notes stay *M*-shaped while new queries arrive in a new shape; the accumulated memory could retrieve worse *precisely because* the base model improved. This is distinct from the known cost of swapping the *embedder* (§7) — re-embedding fixes that, but not this, because the text itself carries the retired model's shape.

## 2. The idea: a "shape" of language

Every model has a characteristic way of expressing an idea — not *what* it says but *how*: which words it reaches for, sentence rhythm and structure, punctuation, whether it runs terse or elaborated, how it hedges. Call that its **shape**. Humans have shapes too, more idiosyncratic. We do not need the strong claim that AI text is uniformly "tighter" than human text; the weak, defensible version is enough: text from a given model family is *separable* in embedding space from human text and from other families (§7). If that separability exists, two texts that share a shape can sit closer than their meaning alone would put them.

The retriever here, `e5-small`, is *trained* to ignore surface phrasing — a paraphrase/semantic-similarity model built so that "the build breaks on accented paths" and "gradle fails when the user directory has an é in it" land in nearly the same place. So any shape effect that survives it is a **residual** surface sensitivity, not crude word-overlap. That makes it easy to miss and easy to mismeasure, which is why the design is careful, and why a lexical baseline runs alongside every number — and why the two tasks matter: how much a shape can express itself depends on how much room the task leaves for it.

## 3. The question, made precise

Three roles are usually blurred, and separating them is the whole method:

- **note-author** — the model (or human) that wrote the stored note.
- **query-author** — the model (or human) that phrases the recall query.
- **retriever** — the fixed embedder (`e5-small`) that matches query to note; a third party, never changed across the study.

**Claim under test.** Holding semantic content and the retriever fixed, retrieval of a note by a query succeeds more when note-author and query-author share a shape, and degrades as their shapes diverge — a *residual* beyond lexical overlap. Because the room a shape has depends on the task, we test it at two compression levels: paraphrase (~1×) and summarization (~11×).

## 4. Hypotheses

- **H1 — self-recall (primary).** A query in an author's own voice retrieves that author's own note better than it retrieves the same content written by another author. A null (residual crosses zero) is itself a real finding.
- **H2 — style alignment.** Deliberately matching a note's register to the query's register improves retrieval beyond lexical overlap.
- **H3 — authorship.** Human queries prefer human-written notes over AI-written notes of the same content.
- **H4 — migration cost.** Re-authoring a note with a different model degrades that note's retrieval by a fixed query — the continuity number. *(Deferred; see §8.)*

## 5. Method

The load-bearing choice is to **hold content fixed and vary only authorship/shape**, so any retrieval difference is attributable to *how* something is written, not *what* it says. Each effect is reported as a **self-pick rate** against its chance baseline, beside its **BM25** value; the residual `e5 − BM25` isolates the paraphrase-invariant slice. Both matter: the self-pick rate measures the whole fingerprint, the residual the part a meaning-model catches beyond word-overlap.

**5.1 Two corpora (both 150 facts, same competition).**
- **#0 — paraphrase (MS MARCO v1.1).** 150 real query–passage pairs; each passage is a one-sentence answer (median 63 words). The passage is the shared content and doubles as the human note; the query is the human query. Rewriting it barely compresses it (~1×) — little room for a compression voice.
- **#1 — summarization (AnswerSumm).** 150 StackExchange answer threads (median **731 words**) drawn by **stratified round-robin across 28 communities** (cooking, aviation, sci-fi, travel, English-usage, …) so the source register is *varied*, not uniformly formal. Each is compressed to a ~50-word note — **~8–15×**, the realistic memory case. The attached question is a real human query; the dataset's reference summary is the human note. Two arms per author (`docs/decisions/0004` Part 6): **free** (summarize the source in your own voice — realistic, carries content-selection) and **ctrl** (write up a *shared*, neutrally-extracted key-point list — content fixed, voice free), so a content-selection confound can be measured, not assumed away.

**5.2 Authors and voices (content held fixed).** Every author writes every fact's note:
- **Claude tiers** — Opus, Sonnet, Haiku — each in **five registers**: `default` (natural voice) plus four *deliberately imposed tones*, `formal`, `casual`, `terse`, and `franglais` (Quebec English–French code-switching). A controlled shape manipulation: same author, same content, different surface.
- **Cross-family local models** via Ollama — **Llama-3.2-3B, Qwen-3.5-4B, Gemma-4-e2b** — natural voice. Different vendors and lineages are where genuine shape divergence should live.
- **A Qwen2.5 size ladder** — 0.5B/1.5B/3B/7B/14B — one family, only size varying, to put size on a real axis.

**5.3 Queries.** The primary is each author's **own-note recall query** — a search query written from *that author's own note*, blind to the source: the actual "recall what I wrote" scenario. (A passage-derived query and the real human query are also generated.) Notes and queries are made in isolation, so a query never sees a competing note. Caveat, stated once and carried throughout: the recall query is derived *from* the note it must later find, so part of self-pick is note→query overlap, not voice — with passage-derived queries instead, the whole effect collapses to chance.

**5.4 Content-fidelity gate.** A model *not* among the authors (**Fable-5**, blinded to author identity) judges every note against its source for over- and under-inclusion; drifted notes fail the "same content" premise and are gated out, with the drop rate reported. This matters far more under summarization, where compression gives models room to drift (§6.0).

**5.5 The instrument.** For each fact, the competing documents are the *same content written by the different authors/registers*, so **only phrasing can decide the ranking**. Each author's recall query must pick its own note out of the group; the self-pick rate is compared to a fixed chance baseline (1/k), and — because e5 and BM25 self-pick share that baseline — cross-dataset comparisons are made only at a **matched competition size** (same roster, same k). *(An earlier "findability" instrument that hid a note among ~9,000 unrelated passages was removed: at ≈0.9 it is near-ceiling and cannot show a shape effect by construction — see §6.6 and `reconciliation.md`.)*

**5.6 Statistics and reproducibility.** The unit is the fact; intervals are fact-level bootstrap CIs (10k resamples, seeded); contrasts are paired within fact. One dataset-agnostic engine (`scripts/analyze.py`) computes the whole metric set on both corpora with every roster / competition-size / stylometry-basis **pinned explicitly**; each number is an append-only row in `results/<dataset>/metrics.jsonl`. Results reproduce from the committed corpus, not from re-running generation.

## 6. Results

Every subsection below shows **both datasets**. Read §6.0 first for the relation; §6.1–6.5 are the per-metric detail; §6.6 the audit trail; §6.7 the synthesis.

### 6.0 The two datasets, in relation

Compared only at a matched competition size — `#0 core-local·default` ↔ `#1 core-local·free`, three same-vendor local models, own-note recall, chance ⅓:

| self-pick, matched K=3 | #0 paraphrase | #1 summarization | Δ |
|---|---|---|---|
| source length (median words) | 63 | 731 | ×11.6 |
| e5 self-pick | 0.498 | 0.751 | +0.253 |
| bm25 self-pick | 0.436 | 0.707 | +0.271 |
| **e5 — fidelity-gated** | 0.498 (drift≈0) | **0.697** (n=76 faithful) | **+0.200** |
| residual (e5−bm25) | +0.062 | +0.044 | flat |

**The fidelity gate — enforced, not assumed.** #1's local models drift on ~¼ of their summaries (§6.1). A *drifted* note is **different content**, so it is trivially self-identifiable, inflating raw self-pick exactly where drift happens; #0 is effectively drift-free (paraphrase). The parity-correct comparison therefore **drops any fact where a competitor's note is Fable-flagged unfaithful** (n=76/150 survive): e5 **0.498 → 0.697**. The ungated 0.751 was modestly inflated, but **the jump survives the gate**.

**What grows, and what it means.** Compression makes a model's own note far more self-identifiable (≈7-in-10 vs ~½) — but **both scorers rise together** and the residual stays flat, so the fingerprint compression unlocks is **lexical**: word choice and what each model keeps, exactly what a paraphrase-invariant embedder discounts. The rest of §6 shows this pattern is the *same* on every metric.

### 6.1 Corpus and fidelity

Both corpora are 150 facts. Fidelity, judged blind by Fable-5 against each source: on **#0 paraphrase** the Claude rewrites are near-perfect (Opus 150/150, Sonnet 149/150, Haiku 147/150) and — a near-verbatim task — drift is minimal by construction. On **#1 summarization**, where models genuinely compress, a real gap opens (free arm):

| faithful rate (#1, Fable-5 blinded) | Llama | Qwen | Gemma | Haiku | Sonnet | pooled |
|---|---|---|---|---|---|---|
| free arm | **0.732** | **0.725** | 0.919 | 0.946 | 0.973 | 0.859 |

So the **local models drift on ~¼ of their summaries** while Claude stays faithful — correcting an earlier unsupported "local comparably high" claim, and the reason the headline self-pick is fidelity-gated (§6.0). A worked example of one fact across all voices — including genuine franglais such as *"le coût benchmark pour framer les murs de sous-sol est entre 2,51 $ pis 3,17 $ le pied carré"* — is in `corpus/public/`.

### 6.2 Self-recall: strong under compression, but lexical everywhere (the headline)

Each model recalls its own note against the five other same-content notes (chance 0.167). Self-*picking* — the diagonal being the row-max — is near-universal under paraphrase and **fully universal under summarization**, and much stronger there. But the part that survives the BM25 baseline behaves oppositely across the two tasks:

| model | #0 e5 | #0 residual (e5−BM25) | #1 e5 | #1 residual |
|---|---|---|---|---|
| **qwen**   | 0.380 | **+0.207 [+.127,+.287]** | 0.631 | **+0.000** |
| **llama**  | 0.327 | **+0.107 [+.013,+.200]** | 0.564 | +0.040 |
| gemma  | 0.300 | +0.073 [−.013,+.160] | 0.678 | +0.047 |
| opus   | 0.193 | +0.047 [−.033,+.127] | 0.416 | +0.000 |
| sonnet | 0.193 | +0.040 [−.033,+.113] | 0.362 | −0.047 |
| haiku  | 0.407 | −0.180 [−.280,−.080] | 0.396 | −0.040 |
| **pooled** | 0.300 | **+0.049 [+.012,+.084]** | 0.508 | **+0.000 [−.037,+.037]** |

Read it across a row. **Every model's self-pick rises** (e5 columns) — compression makes own-writing more findable for all of them. But **the semantic residual collapses to null for every model** (#1 residual ≈ 0 throughout, pooled 0.000), where under paraphrase it was **model-specific**: pronounced in Qwen (+0.207), real in Llama (+0.107), null within the Claude tier. The single most telling cell is **Qwen +0.207 → +0.000**: the one model with a genuine paraphrase-invariant own-voice loses it under real compression, because the enlarged *lexical* fingerprint swamps it. *(These residuals are ungated; the residual subtracts BM25, cancelling the drift that would inflate both scorers, so "lexical everywhere" is robust to the §6.1 fidelity gap — the gate matters for the raw rate, §6.0, not the residual.)*

**Within the Claude family the null reproduces on both tasks** (own-note residual −0.009 #0 / −0.007 #1, full Opus/Sonnet/Haiku tier): Claude tiers pick their own note above chance but never beyond word-overlap, on either task — a stable finding, not a #0 artifact.

**Does it depend on model size?** A Qwen2.5 ladder (0.5B–14B), identical competition:

| e5-self vs log-params | #0 paraphrase | #1 summarization |
|---|---|---|
| trend r | **−0.04** (flat; residual an inverted-U, peak ~3B) | **+0.60** (self-pick rises with size) |

Under summarization bigger models self-pick more — but dropping the invalid 0.5B rung (it regurgitates, below the ~2B summarization floor), the e5 trend strengthens to +0.72 **and BM25 also rises to +0.37**: not a clean lexical→semantic shift, both scorers climb with size. Any trend anchored on 0.5B is flagged, not headlined.

### 6.3 Manufactured shape: register-matching is lexical in both

Beyond natural voice, we impose four registers on each Claude tier and ask whether a register-matched query picks its own register's note out of the four (chance 0.25):

| register | #0 e5 / BM25 | #1 e5 / BM25 |
|---|---|---|
| formal | 0.71 / 0.70 | 0.72 / 0.74 |
| casual | 0.37 / 0.34 | 0.50 / 0.64 |
| terse | **0.25 / 0.44** | 0.65 / 0.75 |
| franglais | 0.64 / 0.72 | **0.82 / 0.86** |
| **pooled residual (e5−BM25)** | **−0.056 [−.081,−.031]** | **−0.073 [−.098,−.049]** |

Register-matching clearly aids retrieval — but on nearly every register **BM25 meets or beats e5**, so the pooled residual is negative in both tasks: the semantic retriever *discounts* the match. **Franglais** is the strongest and most self-contained register (its French tokens are unmistakable, and it is almost never picked by another register's query); **terse** is where e5 struggles most (stripping a note to keywords removes exactly the meaning e5 leans on, leaving only the words BM25 reads). Manufactured shape, like the authorial fingerprint, lives in the lexicon.

### 6.4 Authorship and stylometry, both datasets

**Human-vs-AI authorship.** Does a real human query prefer the human note over an AI note of the same content? Above chance, but **lexically** in both tasks — the residual is negative (#0 −0.213, #1 −0.120): the human note's edge is word-overlap (partly an MS MARCO selection artifact), not a semantic authorship bonus. So AI-authored memory notes are not a retrieval liability under a paraphrase-invariant embedder.

**Stylometry (surface features, independent of e5).** For the same fact, how far apart do authors' notes sit in style? The Claude tiers cluster more tightly than the local models on **both** tasks (within-Claude minus within-local style distance −1.43 #0 / −0.23 #1, a fair 3-tier-vs-3-tier comparison), but the gap **shrinks ~85%** once summarization gives Claude room to impose a voice. So the homogeneity behind the §6.2 within-Claude null is partly *task-induced*, not a fixed family property — which weakens, without eliminating, the "shared harness" reading of that null (§8.2).

### 6.5 Tone as a retrieval *hazard* (dataset #0)

The tests above ask whether shape helps you find your *own* note; the more consequential question for a live memory is whether shape *hurts* — can a note that merely shares the query's tone, but answers the **wrong** fact, bury the correct note in another tone? We stack the correct note (default tone) against N decoys that are other facts' notes in the query's tone, drawn from the *topically-nearest* facts, and sweep N:

| N | e5 gap (random / hard) | BM25 gap (random / hard) |
|---|---|---|
| 1  | +0.000 / +0.007 | +0.080 / +0.094 |
| 21 | +0.004 / +0.010 | +0.039 / +0.047 |

**The semantic retriever is effectively immune** — even against topically-nearest tone-matched decoys the correct note is retrieved >99% of the time (the nearest decoy sits at e5 cosine 0.819 to the query vs 0.909 for the gold; content dominates tone by ~0.09). **BM25 is mildly susceptible** — a tone-matched wrong note costs the correct one ~8–10pp, non-compounding. So tone-matching acts as a **lexical false-positive** a keyword retriever partly falls for and e5 discards. *(This hazard sweep was run on #0; the #1 analog is a clean follow-up.)*

### 6.6 A note on method evolution and audits

The instrument is the product of **three** independent adversarial audits, in [`../docs/decisions/`](../docs/decisions/). `0002` caught a distractor-pool contamination and moved to a self-distraction corpus with a mandatory BM25 residual. `0003` (a stronger held-out model) showed an intermediate "the shape is an illusion" reading rested on a non-scale-invariant residual and a degenerate query probe, and prescribed the same-content competition used here. `0005` (a held-out Fable-5 audit) targeted the summarization layer: it caught a fabricated-by-typo baseline (0.43/+0.069 → **0.436/+0.062**), the "self-pick = voice" over-reading (the derivation caveat, §5.3), and — decisively — that the #1 numbers no longer reproduced because rosters/inputs had been mutated in place. That triggered a **full reconciliation** ([`../results/reconciliation.md`](../results/reconciliation.md): every published number recomputed and tiered by whether it reproduced) and the rebuild into the pinned engine and ledger of §5.6. The near-ceiling "findability matrix" was removed here as a mistake. The corrections are load-bearing; the audit trail is part of the evidence.

### 6.7 What it means

- **Models near-universally recall their own writing, and compression makes it dramatic** — under summarization the diagonal is the row-max for all six models and self-pick runs 0.36–0.68 (2–4× chance).
- **But "genuine shape" beyond word-overlap barely exists, and shrinks with compression.** Under paraphrase it is model-specific (real in Qwen/Llama, null in Claude); under summarization it is **null for every model**, Qwen included (+0.207 → +0.000). The enlarged fingerprint is lexical — word choice and what is kept.
- **Every manufactured or authorship effect is lexical too** (§6.3–6.4): register-matching and human-vs-AI both move BM25 and are discounted by e5, on both tasks.
- **Shape can interfere, but only lexically** (§6.5): a tone-matched wrong note buries the correct one ~8–10pp under BM25 and ~nothing under e5.

For a memory-system builder: coupling a memory to one model's voice makes its notes markedly more *self-findable* under realistic (summary) memory formation, but that advantage is **lexical** — it would survive a keyword or hybrid retriever and largely wash out under a paraphrase-invariant one; and a keyword/hybrid retriever carries a small real risk of surfacing tone-matched-but-wrong notes. Using AI-authored notes is not a retrieval liability under e5. The one caveat that bounds all of it: because each recall query is derived from its own note, part of the measured self-pick is derivation, not voice.

## 7. Related work *(summary; full map with links in [`../docs/brief.md`](../docs/brief.md) §7)*

Four established lines plus a framing bound this, and the contribution is their synthesis:

- **Synthetic-vs-real query shift.** LLM-generated queries inflate retrieval numbers versus real users — the closest neighbor to our eval-honesty point, but framed as *synthetic vs real style*, not *author-model shape*.
- **LLM self-preference in judging.** Models favor their own generations as judges, linked to self-recognition. Our claim is the analogue in *retrieval*; our answer is "behaviourally yes, but lexically."
- **Human-vs-AI embedding geometry.** The substrate under "shape": model-family text is separable by origin in embedding space. We rely only on separability.
- **Embedder migration.** Swapping the *embedder* degrades retrieval unless you re-embed. Our migration concern is orthogonal — swap the *author*, hold the embedder — and re-embedding does not help, because the text carries the old shape.
- **Generative retrieval (retriever = author).** When one model writes and retrieves, query↔note alignment is designed in. Our fixed third-party embedder is the opposite end, which is why a residual shape effect here would matter.

## 8. Limitations & threats to validity

### 8.1 Why two instruments (paraphrase and summarization)

A real agent memory is not a rewrite of one passage; it is formed by **summarizing** a section of a conversation — deciding what to keep, drop, compress, and frame — and those choices are where a model's shape most expresses itself. So we run the phenomenon at two compression levels: paraphrase (#0), where content is pinned and there is little room for a compression voice, and summarization (#1), the realistic case. The pairing is the point: it shows the effect is real and grows with compression **behaviourally**, yet its *paraphrase-invariant* component does not grow — it disappears. Neither task alone would show that; #0 alone under-counts the behaviour, #1 alone cannot tell the lexical fingerprint from a semantic one without the #0 contrast. The remaining open instrument is a *multi-turn transcript* memory (longer, messier context than a single thread), the natural next compression step.

### 8.2 Other threats

- **Single small embedder.** All semantic results use `e5-small`; a second embedder (`nomic-embed-text`) is available locally for a robustness pass and is not yet run. A larger paraphrase-invariant model could show more or less residual shape.
- **Own-note derivation.** The recall query is written from its own note, so part of self-pick is note→query overlap, not voice; passage-derived queries collapse the effect to chance. The self-pick rate should be read as "how identifiable is a model's note *from a query it would write to find it*," which is the real memory scenario but not pure voice.
- **The within-Claude null and Claude-voice homogeneity.** The Claude tiers cluster ~17–20% tighter in style than the local models on #0 (7.09 vs 8.52) — shared Claude Code generation harness, genuine family similarity, or both; we cannot separate these without raw-API Claude. This homogeneity handicaps a self-recall test on Claude notes, so "absent within Claude" should read as "absent *or* suppressed." The null now reproduces on **both** datasets (§6.2), and the homogeneity **attenuates ~85% under summarization** (§6.4) — so it is partly task-induced, but a raw-API Claude replication remains the clean resolution.
- **Absolute difficulty / borderline significance.** Contrasts (residuals, self-pick vs chance) carry the claims, computed on same-baseline competitions; the #0 cross-family residual (+0.062) has a CI lower bound near zero and warrants replication.
- **Generation is not bit-deterministic.** The committed corpus is the reproducibility anchor; results reproduce from the data.
- **Migration cost (H4) not yet measured** — a clean follow-up now that both corpora exist.

## 9. Reproducing

Results reproduce from the **committed corpus** via one command per dataset. Retriever `intfloat/multilingual-e5-small`, CPU, offline; all intervals seeded fact-level bootstraps (10k).

- **Engine:** `python scripts/analyze.py <msmarco|answersumm>` computes the whole metric set with pinned rosters and writes the append-only ledger `results/<dataset>/metrics.jsonl`.
- **Cross-dataset:** `python scripts/cross_dataset.py` → `results/cross_dataset.md` (matched-K relation).
- **Corpora:** `corpus/public/` (#0: MS MARCO passages, Claude notes/queries × 5 registers, local + size-ladder notes/recalls) and `corpus/answersumm/` (#1: sources, key-points, local + Claude notes/recalls × free/ctrl + 4 registers).
- **Audit trail & verification:** `docs/decisions/0002`, `0003`, `0005`; `results/reconciliation.md` (every prior number recomputed).

---

*Changelog.* `1.2-dataset-parallel` (2026-07-10) — reorganized §5–6 around **metrics, dataset-parallel**: every result now shows #0 and #1 side by side (the headline §6.2 per-model table puts Qwen's +0.207 → +0.000 in one row); §5 describes both corpora; §8.1 reframed from "the primary limitation" to "why two instruments." Generated the **full Claude tier including opus** and the tone registers on #1, plus a Fable-5 fidelity gate. Key finding sharpened: under summarization self-pick is universal and strong (all six diagonals row-max, 0.36–0.68) but the semantic residual is **null for every model** (pooled 0.000); the within-Claude null reproduces on both datasets. `scripts/analyze.py`, `scripts/cross_dataset.py`.  `1.1-parity-reorg` (2026-07-09) — third audit (Fable-5, `0005`) + full **reconciliation**: #0 core reproduced exactly; the #1 layer had drifted from in-place file mutation (K silently 3→5; stylometry z-basis absorbed ladder notes) and one baseline was fabricated-by-typo (0.43 → 0.436). Rebuilt into one pinned engine + append-only ledger; added the cross-dataset relation layer (§6.0) and the fidelity gate. §6.3 findability matrix removed as a mistake.  `1.0-summarization` (2026-07-09) — dataset #1 (AnswerSumm) added; self-pick jumps under compression but stays lexical (both scorers rise, residual flat). Earlier per-arm history in git and the decision records.
