# Does a model retrieve its own notes? Authorial voice versus word overlap in embedding retrieval, across two compression regimes

*A clean-room findings paper. Every number is drawn from the append-only metric ledgers
(`results/metrics.jsonl`, `results/answersumm/metrics.jsonl`) and the cross-dataset relation
layer (`results/cross_dataset.md`); every self-pick is reported with its lexical twin and the
semantic-minus-lexical residual, labelled by roster, competition size K, arm, and scorer.*

---

## Abstract

In a persistent-memory system, one model writes a note, the note is stored, and a **fixed
third-party embedder** — `intfloat/multilingual-e5-small` (**e5**) — later retrieves it. We ask a
narrow, mechanical question: does a model find *its own* note more easily than it finds the **same
information written by someone else**, holding content and the retriever fixed? This would be a
"language-shape" or authorial-voice effect: a fingerprint the writer leaves that the retriever can
read back.

We test it with a **same-content competition**. For each fact, several authors write the same
content; each author then poses a recall query and must pick its *own* note out of the
identical-content group (chance = 1/K). Beside every semantic (e5) score we run a **BM25 lexical
baseline** on the identical texts. The estimator of interest is not the self-pick rate — it is the
**residual, e5 self-pick − BM25 self-pick**: a self-pick that BM25 also sees is word overlap; only a
self-pick that *survives* BM25 is paraphrase-invariant shape. We run the whole battery at two
compression levels: **#0 paraphrase** (MS MARCO one-sentence answers, ~63-word sources, ~1×
compression) and **#1 summarization** (AnswerSumm ~730-word StackExchange threads across 28
communities, compressed ~12× into ~50-word notes).

The result is consistent across three independent tests (self-recall, register alignment, human-vs-AI
authorship): **a semantic retriever offers no robust, paraphrase-invariant reward for authorial voice —
and for a matched register or a human author it actively discounts the surface signal that a keyword
index rewards.** Raw self-pick is high and rises sharply with compression (pooled e5 0.498 → 0.697 for
the local trio on the fidelity-gated comparison, +40 %; 0.751 ungated but drift-inflated), but the rise
is **lexical** — BM25 rises in lockstep and the residual does not grow. The only place a *semantic*
residual clears zero is the paraphrase regime, and there it is **model-specific**: in a 6-way
competition Qwen shows +0.207 [+0.127, +0.287] and Llama +0.107 [+0.013, +0.200], while Opus and Sonnet
are null and Haiku is significantly negative. Under 12× compression
**every** model's residual collapses into its confidence interval around zero (pooled +0.002 [−0.036,
+0.040]); Qwen's edge goes +0.207 → +0.000. Deliberately matching a note's register and preferring a
human author both raise self-pick, but in both cases BM25 ≥ e5 (residual < 0) — the "shape" is again
lexical. **The headline for practitioners: with a semantic retriever, a model has no reliable,
content-controlled advantage at finding its own notes; whatever self-advantage exists is word overlap,
which the embedder specifically down-weights, and it does not grow — it shrinks — as notes become real
compressed summaries.**

---

## 1. The question, and why it is subtle

Agentic systems increasingly keep a **persistent memory**: the model writes a note now, the note is
embedded and stored, and later the same (or another) model issues a query that a vector search must
match back to the note. A natural intuition is that a model writes in a recognizable way, so it should
be unusually good at re-finding *its own* notes — an authorial "voice" that the embedding geometry
preserves.

The intuition is easy to confirm by accident and hard to confirm honestly. Two confounds sit directly
on top of it:

1. **Content.** If two notes differ in *what they say*, the one whose content matches the query wins —
   nothing to do with voice. Any voice claim must hold content fixed.
2. **Words.** If a note re-uses the query's words, a plain keyword index finds it. That is lexical
   overlap, not a semantic fingerprint. A voice claim that a semantic retriever adds nothing over a
   keyword baseline is not a voice claim at all.

The design below removes (1) by construction (same content, different authors, one competition per
fact) and instruments (2) explicitly (a BM25 baseline on the identical texts, and the residual as the
sole claim). A third, subtler confound — that the recall query is generated *from the very note it
must find* — is measured, disclosed, and discussed rather than hidden (§2.5).

This study is the product of three rounds of independent adversarial audit (recorded in
`docs/decisions/0002`, `0003`, `0005`). Each round retracted an over-claim: a pilot "shape" effect
that a token-overlap ranker reproduced exactly (0002); an "illusion" proof that turned out to be a
scale artifact whose motivating scenario was never tested (0003); and a summarization "reframe" that
was quietly reported on drifted files at the wrong competition size (0005). What survived is deliberately
modest, and it is what this paper reports.

---

## 2. Method

### 2.1 The same-content competition (self-pick)

For a given fact and a fixed **roster** of K authors, all K authors write a note of the same content.
Each author independently writes a **recall query** — "what did I store about this?" — and the query is
scored against the K identical-content notes. The author **self-picks** if its own note ranks first
(argmax). With K notes and no signal, self-pick = 1/K (**chance**). This is the primary instrument
(metric M5); it is ceiling-free and informativeness-free, because every competitor holds the same
content and the only thing that differs is how each author wrote it.

Two rosters carry the paper, each matched *within* its own comparison:

- **`core_local`** — the three same-vendor local models (llama-3.2-3b, qwen-3.5-4b, gemma-4-e2b),
  natural voice, **K = 3, chance 0.333**. This is the *only* cross-dataset-comparable roster (same
  authors exist in both datasets), so all compression comparisons use it.
- **`all`** — the full six-author field (three Claude tiers + the three locals), **K = 6, chance
  0.167**. Used for the per-model "which author has shape" story, because it is a harder competition
  and it is matched between datasets. **Numbers from the two rosters are not interchangeable**: a
  residual quoted at K = 6 (`all`) is a different competition from one quoted at K = 3 (`core_local`),
  and this paper labels every number with its roster and K for exactly that reason.

### 2.2 Two scorers, one estimator: the e5 − BM25 residual

Every competition is scored twice on the **identical note texts**:

- **e5** — the fixed semantic embedder `intfloat/multilingual-e5-small`, cosine over normalized
  `passage:`/`query:` embeddings. This is the "meaning scorer" and the retriever the memory system
  actually uses.
- **BM25** — a classical lexical index (k1 = 1.5, b = 0.75) over the same texts. This is the "word
  scorer": it can only exploit token overlap.

The claim is never the e5 self-pick. It is the **residual = e5 self-pick − BM25 self-pick**, with a
fact-level 10 000-sample bootstrap 95 % CI. The logic: BM25 captures the lexical component of any
self-advantage; whatever e5 finds *beyond* BM25 is the paraphrase-invariant, semantic component — the
part that would deserve the word "shape." A residual whose CI includes zero means the semantic
retriever adds nothing over keywords; a **negative** residual means the embedder actively discounts the
signal that keyword overlap sees.

### 2.3 Two compression regimes (two co-equal datasets)

The same battery runs on two datasets that differ almost only in how much the note compresses its
source. Both have **150 facts**.

| | **#0 paraphrase** | **#1 summarization** |
|---|---|---|
| Source | MS MARCO answer, median **63 words** | AnswerSumm answer thread, median **731 words** |
| Domain | mixed web answers | **28 StackExchange communities** (travel, cooking, aviation, history, gaming, buddhism, …) |
| Note length (local trio) | ~31–45 words | ~51–66 words |
| Compression (source ÷ note) | ~1–2× | **~11–15×** (human reference 8.2×) |
| Voice room | little (restate one sentence) | real (choose what to keep, in your own words) |
| Arms | one (own voice) | **two** — `free` and `ctrl` (§2.4) |

The compression multiple between the two datasets is **≈ 11.6×** (731 / 63 median source words). #0 is
where the design *cannot* imprint a compression voice (there is nothing to compress); #1 is where memory
formation is realistic. Presenting them side by side is the point of the study — the question is whether
the shape effect *grows* when notes finally have room to differ.

### 2.4 Authors, registers, and the two summarization arms

**Authors.** Claude opus / sonnet / haiku; local llama-3.2-3b / qwen-3.5-4b / gemma-4-e2b; a Qwen2.5
**size ladder** (0.5 / 1.5 / 3 / 7 / 14 B); and a **human reference** (the dataset's own gold answer,
which doubles as a same-content human note at no cost). The three Claude models were also each run in
**five registers** — default, formal, casual, terse, and *franglais* — to manufacture a deliberate
style difference and test whether a register match helps retrieval (M6). A genuine franglais note from
#1 (haiku, "how can I visit Antarctica?"):

> *Y'a trois façons d'aller en Antarctique: des cruises (à partir de 5k\$), expéditions customisées, ou
> fly over. Les petits bateaux te laissent débarquer, les gros non. […] En novembre, tu peux avoir 50%
> off — c'est malade!*

**The two #1 arms** exist to defuse a real confound (recorded in `0004` Part 6). Under free
summarization models **select different facts** to keep, and the recall query inherits that selection —
so a self-pick could come from *content overlap*, not voice, and because selection is semantic it would
inflate the **e5** residual specifically (the worst direction: it would fake a semantic shape). So #1
runs two arms:

- **`free`** — summarize the thread in your own voice (realistic; carries selection).
- **`ctrl`** — a single neutral pass extracts a shared **key-point list**, and every author writes *those
  same points* up in its own voice. Content is pinned; only voice is free. This is the clean shape
  measurement; `free` is the realistic one.

If the content-selection confound were manufacturing a semantic residual, `free` would show a larger
residual than `ctrl`. It does not (§3.1) — a controlled null that strengthens the finding.

### 2.5 Statistics, gating, and the derivation caveat

- **CIs.** Every value carries a fact-level 10 000-sample bootstrap 95 % CI (fixed seed; verified
  seed-invariant to ≈0.007). Residual CIs are bootstrapped on the paired per-fact e5−BM25 difference.
- **Fidelity gate (#1 only).** A blinded judge (Fable-5) scored each #1 note for faithfulness to its
  source (M1). Local models drift on about a quarter of summaries (§3.7). A drifted note is *different
  content*, so it is trivially self-identifiable and inflates raw self-pick exactly where drift happens.
  #0 paraphrase is effectively drift-free. Therefore the **honest #1 headline is fidelity-gated**: drop
  any fact where a competitor drifted (76 of 150 survive) and recompute. We lead with the gated number
  and report the ungated one as drift-inflated.
- **The derivation caveat (load-bearing, stated here and again at the lead result).** Each recall query
  is written *from the note it must find*. So part of any self-pick is **note → query derivation**, not
  voice: my query is about the facts I kept and phrased the way I phrased them. The earlier audit (0003)
  ran the control — when queries are derived from the shared *source passage* instead of the author's own
  note, e5 self-pick collapses to chance (0.324 [0.281, 0.368] at K = 3, indistinguishable from 0.333),
  while a small BM25 lexical self-preference remains (+0.048 [+0.007, +0.088]). Read together: **the e5
  geometry alone carries essentially no self-preference; what self-pick exists rides on note→query
  wording, and even that the semantic embedder does not amplify.** Self-pick therefore *overstates*
  authorial fingerprint; the residual is the honest quantity.
- **Roster/K/arm/scorer pinning.** The single failure mode behind two prior retractions was *writing new
  authors into a shared file that another calculation read* — silently changing a competition's K or a
  stylometry basis. The current engine declares every roster, K, chance, arm, and z-basis explicitly and
  writes an **append-only ledger** (one row per number, with git SHA and input files). #0's frozen
  numbers reproduce to the decimal through this engine (`results/reconciliation.md`, Tier 1).

### 2.6 What reproduced (audit trail in one paragraph)

The #0 paraphrase core reproduces **exactly** on independent recompute (pooled residual +0.049 [.012,
.084]; every per-model residual; tone −0.056; the size ladder). The #1 headline reproduces at its true
configuration once K is pinned (trio K = 3), having previously drifted to K = 5 in a shared file. One
prominent baseline number was a typo (bm25 0.43 → the true 0.436). The old "easy findability" test
(retrieving a note from a large random pool, which sits near 0.9 and cannot show shape by construction)
was **cut** as misleading. These are documented in `0005` and `reconciliation.md` and are part of the
evidence, not a footnote to it.

---

## 3. Results

Reading key: **e5** = semantic scorer, **bm25** = lexical baseline on the identical texts, **residual**
= e5 − bm25 (the shape estimator). A residual whose CI clears zero is a semantic effect over and above
word overlap; a residual ≤ 0 means the embedder discounts what keywords see.

### 3.1 Self-recall — a weak, model-specific semantic residual in paraphrase that vanishes under compression *(central result)*

**Pooled local trio, matched roster (`core_local`, K = 3, chance 0.333):**

| dataset · arm | e5 self-pick | bm25 self-pick | **residual (e5 − bm25)** |
|---|---|---|---|
| **#0 paraphrase** · default | 0.498 [0.453, 0.544] | 0.436 [0.391, 0.482] | **+0.062 [+0.002, +0.120]** |
| **#1 summ.** · free (ungated) | 0.751 [0.711, 0.791] | 0.707 [0.664, 0.749] | +0.044 [−0.002, +0.089] |
| **#1 summ.** · free — **fidelity-gated (n = 76)** | **0.697 [0.636, 0.754]** | **0.667 [0.605, 0.728]** | **+0.031 [−0.035, +0.097]** |
| **#1 summ.** · ctrl (content pinned) | 0.736 [0.696, 0.776] | 0.707 [0.664, 0.749] | +0.029 [−0.020, +0.078] |

Three things to read off this table, in order of importance.

1. **The residual goes from weakly-positive to null.** In #0 the residual **+0.062** just clears zero
   (CI [+0.002, +0.120]). In #1 — whether ungated (+0.044), gated (+0.031), or content-controlled ctrl
   (+0.029) — every residual CI **includes zero**. Compression does not grow the semantic effect; it
   erases the little that was there. This is the opposite of the naive "more room → more voice"
   prediction.
2. **The raw jump is real but lexical.** Self-pick rises sharply from paraphrase to summarization
   (gated e5 0.498 → 0.697, +40 %), but **BM25 rises in lockstep** (0.436 → 0.667). Both scorers climb together,
   so the fingerprint that compression unlocks is *word choice and what gets kept* — lexical — not
   semantic geometry. (And per §2.5, part of even that lexical jump is note→query derivation.)
3. **The content-selection confound did not fake a residual.** `free` (+0.044) ≈ `ctrl` (+0.029), both
   null. The worry that free-summary fact-selection would inflate the e5 residual specifically (0004
   Part 6) is empirically dead: pinning the content changes nothing.

**Per-model, the semantic effect is model-specific in paraphrase and gone under compression** (full
field, `all`, **K = 6, chance 0.167** — a different, harder competition than the K = 3 rows above):

| author | **#0 paraphrase** residual | **#1 summ. free** residual |
|---|---|---|
| **qwen** | **+0.207 [+0.127, +0.287]** | +0.000 [−0.081, +0.081] |
| **llama** | **+0.107 [+0.013, +0.200]** | +0.040 [−0.060, +0.141] |
| gemma | +0.073 [−0.013, +0.160] | +0.047 [−0.040, +0.134] |
| opus | +0.047 [−0.033, +0.127] | +0.007 [−0.087, +0.101] |
| sonnet | +0.040 [−0.033, +0.113] | −0.047 [−0.148, +0.054] |
| haiku | **−0.180 [−0.280, −0.080]** | −0.034 [−0.128, +0.054] |
| **pooled** | +0.049 [+0.012, +0.084] | +0.002 [−0.036, +0.040] |

In the paraphrase regime, **Qwen** and **Llama** are the only authors whose semantic self-preference
clears zero; **Opus and Sonnet are null**, and **Haiku is significantly negative** — the embedder
picks Haiku's terse notes *less* than its already-strong keyword overlap would (Haiku is the most
aggressive compressor, ~29 words, so its lexical self-pick is high and e5 pulls it back). Under 12×
compression **no** model clears zero, and Qwen's standout edge collapses from **+0.207 to +0.000**. The
"who has shape" story is thus: a small, uneven, model-dependent semantic residual that exists only where
there is almost nothing to compress, and disappears once notes are genuine summaries.

**Within-Claude, the semantic residual is null in both regimes** (`claude`, K = 3): #0 pooled residual
−0.009 [−0.067, +0.047]; #1 free pooled −0.007 [−0.063, +0.049]. Claude models do not semantically
prefer their own notes over their sibling tiers' same-content notes at either compression level.

### 3.2 Compression multiplies self-pick — but the gain is lexical, and partly derivational

Section 3.1's first table already carries the cross-dataset relation; the per-fact structure confirms
its character. On #1 free (n = 150 facts), the fact-level Spearman correlations are:

| relation | Spearman ρ |
|---|---|
| compression ratio → e5 self-pick | −0.12 |
| compression ratio → bm25 self-pick | −0.12 |
| e5 self-pick ↔ bm25 self-pick (per fact) | **+0.38** |

Harder-compressed facts do **not** self-pick more (ρ ≈ −0.12, and identical for both scorers). And e5
and BM25 tend to pick the *same facts'* notes (ρ = +0.38) — i.e. they largely respond to **one shared,
lexical signal**, not two independent ones. Compression raises the overall rate but does not create a
semantic channel distinct from the lexical one.

### 3.3 Register/tone alignment — manufactured "shape" is lexical in both regimes

We deliberately manufactured style differences (the five Claude registers) and tested whether a
tone-matched query prefers the tone-matched note among the four registers (M6, chance 0.25):

| tone-match self-pick | #0 paraphrase (passage-query) | #1 summarization (recall-query) |
|---|---|---|
| e5 | 0.492 [0.469, 0.514] | 0.673 [0.651, 0.694] |
| bm25 | 0.548 [0.525, 0.571] | 0.746 [0.726, 0.766] |
| **residual (e5 − bm25)** | **−0.056 [−0.081, −0.031]** | **−0.073 [−0.098, −0.049]** |

Matching a note's register does raise self-pick — but **BM25 ≥ e5 in both datasets**, so the residual is
**significantly negative** and nearly identical across a 12× change in compression (−0.056 vs −0.073).
The semantic embedder *discounts* the register match: a manufactured stylistic fingerprint is exactly
the kind of surface signal e5 is trained to look past. (Query types differ between datasets — #0 uses a
passage-derived query, #1 an own-note recall query — so compare the residual's sign and size, not the
raw rate.)

### 3.4 Human-vs-AI authorship — the human note is preferred lexically, not semantically

Using the dataset's gold answer as a same-content human note, we let the **human query** compete to pick
the human note against the three local models' same-content notes (M3, K = 4, chance 0.25):

| human-note pick by human query | #0 paraphrase | #1 summarization (free) |
|---|---|---|
| e5 | 0.353 [0.280, 0.433] | 0.460 [0.380, 0.540] |
| bm25 | 0.567 [0.487, 0.647] | 0.580 [0.500, 0.660] |
| **residual** | **−0.213 [−0.313, −0.113]** | **−0.120 [−0.213, −0.033]** |

The human query does prefer the human note above chance — but the preference is **lexical** (BM25 far
above e5, strongly negative residual) in both datasets. There is **no semantic authorship bonus**; if
anything the embedder pulls the human note *down* relative to its word overlap. This is the same pattern
as self-recall and tone-matching: a real surface signal that the semantic retriever discounts.

**Three tests, one direction.** Self-recall (residual weakly positive in paraphrase, null under
compression), register alignment (residual negative), and authorship (residual negative) independently
agree: the e5 geometry gives authorial voice **no durable reward** over a keyword baseline — for a
matched register and a human author it actively **discounts** the signal (residual < 0), and the lone
positive, self-recall in paraphrase, is weak and does not survive compression.

### 3.5 Stylometry — Claude's registers cluster tightly (both regimes), but the gap shrinks under compression

Surface-style distance (function-word rates, length, punctuation; z-scored on a pinned basis; higher =
more spread-out voices):

| within-group style distance | #0 paraphrase | #1 summarization |
|---|---|---|
| within-Claude (opus/sonnet/haiku) | 7.09 [6.78, 7.40] | 8.99 [8.72, 9.25] |
| within-local (llama/qwen/gemma) | 8.52 [8.13, 8.92] | 9.21 [8.95, 9.48] |
| **Claude − local** | **−1.43** (Claude tighter) | **−0.23** (Claude still tighter) |

Claude's natural voices cluster more tightly than the local models' in **both** tasks — but the gap
**shrinks ~84%** (−1.43 → −0.23) under real compression. Given room to impose a summary voice, Claude's
tiers diverge more than they can on a one-sentence paraphrase. This matters for interpretation: the
within-Claude self-recall null (§3.1) is *partly* task-induced homogeneity, which weakens — rather than
proves — a "the Claude tiers are just too similar to tell apart" reading of that null.

### 3.6 Size ladder — bigger models self-pick more under summarization, on *both* scorers

Qwen2.5 at 0.5 / 1.5 / 3 / 7 / 14 B, own-note self-recall (K = 5, chance 0.2). **Caveat first:** the
0.5 B rung **regurgitates** the source instead of summarizing (it is below the ~2 B summarization floor
established in `0004` Part 8), so any trend *anchored* on it is invalid. We show the trend with and
without it.

| trend of self-pick vs log(params) | #0 paraphrase | #1 summarization (free) |
|---|---|---|
| e5, incl. 0.5 B | r = −0.04 (flat) | r = +0.60 |
| e5, **excl. 0.5 B** | — | **r = +0.72** |
| bm25, **excl. 0.5 B** | — | **r = +0.37** |

In paraphrase there is **no** size trend (e5 r = −0.04). In summarization, bigger models self-pick more
(e5 r = +0.72 excluding the invalid rung) — but **BM25 also rises with size** (r = +0.37). Because both
scorers climb together, this is **not** a clean lexical-to-semantic transition; the honest statement is
that **bigger models self-pick more, largely lexically.** (Larger models write longer, more distinctive
summaries that any index re-finds more easily.)

### 3.7 Fidelity — the same-content premise is genuinely weaker for local models

The blinded fidelity judge (M1) on #1 free summaries:

| author | faithful rate |
|---|---|
| llama | 0.732 |
| qwen | 0.725 |
| gemma | 0.919 |
| haiku | 0.946 |
| sonnet | 0.973 |
| **pooled** | **0.859** (n = 745) |

Under real compression the **local** models drift on ~1/4 of summaries (llama/qwen ≈ 0.73), while Claude
stays high (0.92–0.97). This is the mechanism behind the fidelity gate in §3.1: an unfaithful note is
different content and self-identifies trivially, which is exactly why the ungated #1 self-pick (0.751) is
modestly inflated relative to the gated one (0.697). It is also a standalone caveat: part of a local
model's #1 self-recall is recalling its own *drifted* content. #0 paraphrase barely compresses, so drift
there is negligible and no gate is needed. (Entity/number overlap across the local trio's free summaries
is low — Jaccard 0.234 — confirming that "same content" is a construction we impose, not a property we
can assume, in the summarization regime.)

---

## 4. Discussion

**What the study licenses.** With a fixed semantic retriever, a model has **no reliable,
content-controlled advantage at re-finding its own notes.** The residual — the only quantity that
isolates a paraphrase-invariant fingerprint from word overlap — is null within Claude at both
compression levels, null for every model under summarization, and clears zero only for two of six models
(Qwen, Llama) in the paraphrase regime where there is essentially nothing to compress. Meanwhile the two
places where a fingerprint is *manufactured* or *expected* — a matched register, a human author — show
**negative** residuals: the embedder discounts the surface signal that a keyword index rewards. Across
three independent tests the direction is the same.

**What the study refutes.** The intuition that *more compression gives voice more room, so the self-
retrieval advantage should grow* is wrong for the semantic channel. Raw self-pick does rise sharply with
compression, and that is a real operational fact — but it is lexical (BM25 tracks it), partly
derivational (queries are written from the notes), and it does **not** open a semantic gap. If anything
the semantic residual shrinks toward zero as notes become real summaries. "Write notes in your own voice
so you can find them later" is not a strategy a semantic retriever rewards.

**Why Qwen, and why it doesn't generalize.** The one non-trivial positive residual (Qwen, +0.207 at
K = 6 in paraphrase) is model-specific, does not survive compression, and is not a size effect (the size
trend is flat in paraphrase and lexical in summarization). It is best read as a quirk of one model's
paraphrase style interacting with e5, not as evidence of a general authorial-voice channel. The
significantly *negative* Haiku residual in the same competition is the mirror image: strong lexical
self-pick that the embedder pulls back.

**Consequences for memory-system design.** If retrieval fidelity of a persistent store matters, the
lever is **lexical distinctiveness and content faithfulness**, not authorial voice. Two design notes
follow directly: (a) since self-pick is substantially word overlap, a store that mixes authors on
identical content will not let a semantic search reliably route a query to the "right" author's note;
(b) since local models drift on ~1/4 of compressed notes, the larger retrieval risk is **content drift**
(a note that no longer says what its source said), which a fidelity gate catches and a voice metric
misses entirely.

---

## 5. Limitations

1. **Derivation.** Recall queries are written from the notes they must find, so self-pick overstates
   authorial fingerprint; the passage-derived control collapses e5 self-pick to chance (§2.5). The
   residual is robust to this (it differences out shared derivation), but absolute self-pick rates are
   not a voice measurement.
2. **One embedder.** Every semantic number is `multilingual-e5-small`. A second embedder (nomic) is
   scoped but unrun; the Qwen residual and the "e5 discounts surface signal" reading are e5-specific
   until replicated. Trends could differ for a larger or differently-trained retriever.
3. **Same-content is imposed, not guaranteed (#1).** Summaries select different facts (Jaccard 0.234);
   the `ctrl` arm and the fidelity gate mitigate this, but the summarization "same content" premise is
   weaker than the paraphrase one by construction.
4. **Two compression points, not a curve.** We have paraphrase (~1×) and summarization (~12×), not a
   dense sweep; "the residual shrinks with compression" is a two-point contrast, not a fitted trend.
5. **Roster asymmetries.** #1 within-Claude includes opus (K = 3) matching #0; some auxiliary #1 arms
   were generated later than #0's. Cross-dataset claims are confined to the matched `core_local` (K = 3)
   and `all` (K = 6) rosters for exactly this reason.
6. **Human "reference," not matched human.** The human note is each dataset's gold answer, not a human
   writing under the same instructions as the models; the authorship result is a query-shape probe, not
   a controlled human-vs-model ceiling.
7. **Provenance history.** Earlier versions of several #1 numbers did not reproduce until inputs were
   frozen and K pinned (§2.6). The numbers here are the reconciled ones; readers should treat any figure
   without a roster/K/arm/scorer label as unverified.

---

## 6. Reproducibility

- **Retriever:** `intfloat/multilingual-e5-small`, CPU, normalized embeddings, `passage:`/`query:`
  prefixes. **Lexical baseline:** BM25 (k1 = 1.5, b = 0.75) on the identical texts. **CIs:** fact-level
  10 000-sample bootstrap, fixed seed (`20260707`), verified seed-invariant to ≈0.007.
- **Data (append-only, never overwritten):** `corpus/public/` (#0) and `corpus/answersumm/` (#1) —
  sources, per-author notes, and own-note recall queries.
- **Engine:** `scripts/analyze.py` computes the whole metric set with every roster / K / chance / arm /
  z-basis declared explicitly, and writes one ledger row per number
  (`results/<dataset>/metrics.jsonl`, with git SHA and input files). `scripts/cross_dataset.py` builds
  the matched-K relation layer (`results/cross_dataset.md` / `.json`). Math primitives live in
  `scripts/englib.py`, copied byte-identical from the original scripts so the #0 numbers reproduce
  exactly.
- **Verification:** `results/reconciliation.md` recomputes every headline number from the committed
  corpus and tiers it by whether it reproduced. **Audit trail:** `docs/decisions/0002`, `0003`, `0005`.
- **Every number in this paper** is a ledger/cross-dataset value quoted with its CI where the ledger
  provides one; no number is estimated or rounded away from its source row.
