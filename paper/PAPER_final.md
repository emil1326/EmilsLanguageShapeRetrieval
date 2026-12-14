# Does a Model Retrieve Its Own Notes? Authorial Voice versus Word Overlap in Embedding Retrieval

**Emilien Devauchelle** · version 2.0, December 2026

*This is the reference version of the paper. It replaces three earlier drafts that stay in this folder for the record: [`PAPER.md`](PAPER.md), [`PAPER_clean.md`](PAPER_clean.md) and [`PAPER_bare.md`](PAPER_bare.md). Appendix B lists what changed and why.*

## Abstract

Language models increasingly keep persistent memories: a model writes a note, the note is embedded, and a later query has to find it again. We ask whether a model finds its own notes more easily than notes with the same content written by someone else, and if so, whether the retriever is reading an authorial voice or simply shared words. For each of 150 facts, several authors write a note with the same content, each author writes a query from its own note, and we record how often the query ranks that note first. Every embedding score is compared with a BM25 score on the same texts. The difference between the two, the *residual*, is the part that word overlap does not explain. We run this on a paraphrase task (MS MARCO, 1 to 2× compression) and on a summarization task (AnswerSumm, 11 to 15× compression), with two embedders, `multilingual-e5-small` and `nomic-embed-text`.

Three results hold with both embedders. First, models find their own notes well above chance, and much more so for summaries than for paraphrases (three local models, chance 0.333: 0.498 to 0.751 with e5, 0.493 to 0.780 with nomic), but BM25 rises just as much (0.436 to 0.707). Second, the pooled residual in this comparison is small (at most +0.088) and does not measurably grow with compression. It is not statistically distinguishable from zero once the content of the summaries is fixed. Third, matching a note's register, or sharing a human author, is rewarded *less* by the embedders than by BM25 on both tasks. One result depends on the embedder: for freely written summaries the residual is not distinguishable from zero with e5 (+0.044 [−0.002, +0.089]) and is positive with nomic (+0.073 [+0.031, +0.118]). In practice, a model's advantage at finding its own notes is mostly shared vocabulary. A semantic voice signal, where it exists, is small and specific to certain models.

## 1. Introduction

### 1.1 Motivation

This study started from an observation made while running a persistent memory for an AI assistant. Recall seemed better when the model asking for a note was the model that had written it. The stored notes and the retriever were the same; only the author of the query changed. The first numbers were small and came from a single model family, so they were a reason to look, not evidence.

The question matters for two practical reasons.

- **Evaluation.** If a memory system is tested with queries written by the model that wrote the notes, the score may be an upper bound that real users never see.
- **Continuity.** If notes carry the voice of the model that wrote them, replacing that model could make old notes harder to find. Re-embedding the notes would not help, because the voice is in the text.

### 1.2 Question

Three roles need to be kept apart:

- the **note author**, who wrote the stored note;
- the **query author**, who phrases the recall query;
- the **retriever**, a fixed third-party embedder that matches the two.

With content and retriever held fixed, does a query find a note more easily when both come from the same author? And is any advantage more than word overlap?

Two confounds can imitate a voice effect. If two notes say different things, the one whose *content* matches the query wins. If a note repeats the query's *words*, a keyword index finds it too. The design holds content fixed as far as possible and measures word overlap directly.

### 1.3 Contributions

- A same-content competition that isolates authorship from content, with a lexical baseline for every number.
- The same battery at two levels of compression, with a control arm that fixes what the summaries say.
- A replication with a second embedder, which confirms most of the findings and limits one of them.
- A control that regenerates the Claude notes without the assistant harness they were first written in, and a repeat with newer Claude models.

## 2. Related work

**Synthetic versus real queries.** Retrieval studies often rely on generated queries whose match to real users is not validated. Sinha et al. [1] find little correlation between retrievability scores from artificial queries and from query logs. Hussain and Nielbo [2] report a large gap between synthetic and production queries in a deployed RAG system, and Brochier et al. [3] study how the choice of query set affects the evaluation of expert finding. These works compare kinds of queries. We ask about the match between the query's author and the note's author.

**Self-preference in language models.** Models used as judges recognize and favour their own generations [4]. Chen et al. [5] find no significant self-preference in a retrieval-augmented setting. Abolghasemi et al. [6] examine how telling a model who wrote a source changes the way it attributes answers. In those studies a language model makes the choice. Here the choice is made by an embedder that is told nothing about authorship.

**Separability of human and model text.** Embeddings can help distinguish human from generated content [7], and author characteristics affect detectors of generated text [8]. An authorial signal in embedding space is therefore plausible. Whether it helps retrieval is a separate question.

**Memory retrieval.** LMEB [9] benchmarks embedding models on long-horizon memory tasks and finds that its scores correlate only weakly with a standard retrieval benchmark. Systems in which one model handles the whole retrieval process, such as Self-Retrieval [10], bring queries and documents together by design. We study the opposite case, a fixed retriever that belongs to neither author.

## 3. Method

### 3.1 Same-content competition

For each fact, the K authors of a *roster* each write a note with the same content. Each author then writes a recall query from its own note, without seeing the source or the other notes. The query is scored against the K notes of that fact only. The author **self-picks** when its own note ranks first. With no signal the self-pick rate is 1/K.

| Roster | Authors | K | Chance | Use |
|---|---|---:|---:|---|
| `core_local` | Llama 3.2 3B, Qwen 3.5 4B, Gemma 4 e2b | 3 | 0.333 | comparisons between tasks |
| `claude` | Claude Opus, Sonnet, Haiku | 3 | 0.333 | one model family |
| `all` | the six authors above | 6 | 0.167 | results per author |
| `ladder` | Qwen 2.5 at 0.5, 1.5, 3, 7 and 14B | 5 | 0.200 | model size |

Rates from different rosters are different competitions and are never compared with each other.

### 3.2 Scorers and the residual

Every competition is scored three ways on identical texts:

- **e5**: `intfloat/multilingual-e5-small` [11], cosine similarity, with its `query:` and `passage:` prefixes. This is the primary retriever.
- **nomic**: `nomic-embed-text` v1.5 [12], cosine similarity, with its `search_query:` and `search_document:` prefixes. This is the replication.
- **BM25** (k1 = 1.5, b = 0.75), computed within each competition. It sees only words.

The quantity of interest is the **residual**, the embedder's self-pick rate minus BM25's. A positive residual means the embedder finds something that word overlap does not explain. A negative one means the embedder gives the match less weight than a keyword index does. Both rates share the same chance level, so the sign of the residual does not depend on the scale used.

### 3.3 Two tasks

| | **#0 Paraphrase** | **#1 Summarization** |
|---|---|---|
| Source | MS MARCO passage [13], median 63 words | AnswerSumm answer thread [14], median 731 words |
| Facts | 150 | 150, from 28 StackExchange communities |
| Median note length, six authors | 29 to 51.5 words | 50 to 66 words |
| Compression, median per author | 1.2 to 2.1× | 11 to 15× |
| Human note | the passage itself | the dataset's reference summary |
| Arms | `default` | `free` and `ctrl` |

Paraphrasing a short passage leaves little room for a personal voice. Summarizing a thread leaves a lot, and it is closer to how agent memories are formed.

Summarization adds a confound: authors also choose *what to keep*, and a query inherits that choice. Task #1 therefore has two arms. In **free**, the author summarizes the thread directly. In **ctrl**, the author writes up a shared list of key points extracted once by a neutral pass. Content is controlled more tightly in ctrl, so it is the cleaner test of voice, while free is the realistic one.

### 3.4 Registers and human notes

The three Claude models also wrote every note in four imposed registers: formal, casual, terse and franglais (Quebec French mixed with English). A query in a given register competes against the four register notes of the same author and fact (K = 4). For instance, Haiku's franglais note on visiting Antarctica begins: *"Y'a trois façons d'aller en Antarctique: des cruises (à partir de 5k$), expéditions customisées, ou fly over."*

For human authorship, the dataset's real question competes against the human note and the three `core_local` notes (K = 4).

### 3.5 Content fidelity

A model that is not among the authors (Claude Fable 5) judged notes against their source without knowing who wrote them. On task #1 it judged the free notes of five authors. The *fidelity-gated* analysis drops every fact where a `core_local` note was judged unfaithful, which leaves 76 of 150 facts. Opus notes on task #1, and the local models' notes on task #0, were not judged.

### 3.6 Statistics

Intervals in the main text are 95% percentile bootstrap intervals with 10,000 resamples of **facts**. All the trials of a fact stay together, because they share the same competing notes. Contrasts between arms of task #1 are paired by fact. Contrasts between tasks treat the two sets of facts as independent. Intervals are not corrected for multiple comparisons, so isolated results on single authors should be read with care. BM25 ties for first place go to the first author listed, as in the ledger. Splitting them evenly does not change any conclusion (`results/robustness.md`).

## 4. Results

### 4.1 Fidelity: local models drift when they summarize

| Author | Faithful, #0 | Faithful, #1 free |
|---|---:|---:|
| Opus | 150/150 (1.000) | not judged |
| Sonnet | 149/150 (0.993) | 145/149 (0.973) |
| Haiku | 147/150 (0.980) | 141/149 (0.946) |
| Gemma | not judged | 137/149 (0.919) |
| Llama | not judged | 109/149 (0.732) |
| Qwen | not judged | 108/149 (0.725) |

Llama and Qwen drift on about a quarter of their summaries. A drifted note has different content, which makes it easier to recognize for the wrong reason. This is why we report the gated analysis.

### 4.2 Self-recall rises with compression, and so does word overlap

Three local models, K = 3, chance 0.333:

| Condition | e5 | nomic | BM25 | e5 residual | nomic residual |
|---|---:|---:|---:|---:|---:|
| #0 paraphrase | 0.498 [0.462, 0.533] | 0.493 [0.451, 0.536] | 0.436 [0.393, 0.478] | **+0.062 [+0.013, +0.111]** | **+0.058 [+0.007, +0.111]** |
| #1 free | 0.751 [0.711, 0.789] | 0.780 [0.742, 0.816] | 0.707 [0.667, 0.747] | +0.044 [−0.002, +0.089] | **+0.073 [+0.031, +0.118]** |
| #1 free, fidelity-gated | 0.697 [0.645, 0.750] | 0.754 [0.702, 0.807] | 0.667 [0.610, 0.728] | +0.031 [−0.035, +0.097] | **+0.088 [+0.022, +0.153]** |
| #1 ctrl | 0.736 [0.693, 0.778] | 0.744 [0.704, 0.784] | 0.707 [0.664, 0.749] | +0.029 [−0.016, +0.073] | +0.038 [−0.004, +0.082] |

*Bold residuals have an interval that excludes zero.*

- **The raw effect is large and grows.** From paraphrase to free summaries, self-pick rises by +0.253 [+0.200, +0.307] with e5 and +0.287 [+0.231, +0.342] with nomic. The fidelity gate reduces the e5 increase to +0.200 [+0.136, +0.266] but does not remove it.
- **The growth is lexical.** BM25 rises by +0.271 [+0.213, +0.329], as much as the embedders. The direct test finds no growth in the residual with either embedder: −0.018 [−0.087, +0.049] for e5 and +0.016 [−0.051, +0.084] for nomic.
- **The embedders disagree on free summaries.** The residual is not distinguishable from zero with e5 and is positive with nomic, with or without the fidelity gate.
- **With content fixed, neither embedder shows a clear residual.** This fits the idea that part of nomic's residual comes from which facts each author keeps. It is not proof: the paired difference between free and ctrl is itself not significant (+0.036 [−0.020, +0.091] for nomic).

These nulls bound the effect; they do not show that it is zero. In the ctrl arm the intervals still allow a residual of about 0.08.

### 4.3 The residual depends on the author

Six authors, K = 6, chance 0.167. Residuals:

| Author | #0, e5 | #0, nomic | #1 free, e5 | #1 free, nomic | #1 ctrl, e5 | #1 ctrl, nomic |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | **+0.207 [+0.127, +0.287]** | **+0.207 [+0.120, +0.293]** | 0.000 [−0.081, +0.081] | **+0.107 [+0.020, +0.188]** | −0.074 [−0.174, +0.027] | +0.060 [−0.027, +0.148] |
| Llama | **+0.107 [+0.020, +0.200]** | **+0.107 [+0.013, +0.200]** | +0.040 [−0.054, +0.141] | **+0.141 [+0.047, +0.242]** | +0.081 [−0.013, +0.174] | +0.067 [−0.034, +0.168] |
| Gemma | +0.073 [−0.013, +0.160] | **+0.107 [+0.020, +0.193]** | +0.047 [−0.040, +0.134] | +0.013 [−0.074, +0.101] | +0.067 [−0.020, +0.154] | +0.027 [−0.060, +0.114] |
| Opus | +0.047 [−0.033, +0.127] | −0.033 [−0.100, +0.033] | +0.007 [−0.094, +0.101] | −0.007 [−0.114, +0.094] | −0.034 [−0.134, +0.067] | −0.027 [−0.128, +0.067] |
| Sonnet | +0.040 [−0.033, +0.113] | +0.080 [−0.007, +0.167] | −0.047 [−0.141, +0.054] | −0.013 [−0.107, +0.081] | **−0.134 [−0.222, −0.047]** | **−0.101 [−0.195, −0.007]** |
| Haiku | **−0.180 [−0.280, −0.080]** | **−0.147 [−0.247, −0.047]** | −0.034 [−0.128, +0.060] | +0.013 [−0.081, +0.107] | +0.060 [−0.047, +0.161] | +0.047 [−0.054, +0.148] |
| **Pooled** | **+0.049 [+0.018, +0.080]** | **+0.053 [+0.018, +0.089]** | +0.002 [−0.035, +0.039] | **+0.043 [+0.006, +0.079]** | −0.006 [−0.045, +0.034] | +0.012 [−0.027, +0.051] |

- **Paraphrase.** Qwen and Llama have a positive residual with both embedders, and Haiku a negative one. Haiku writes the shortest notes (median 29 words) and has by far the highest BM25 self-pick, which the embedders only partly follow.
- **Summaries.** With e5 no author is clearly positive, and Qwen's residual falls from +0.207 to 0.000, a significant drop (−0.207 [−0.320, −0.093]). With nomic, Qwen and Llama stay positive in the free arm, and Qwen's drop is not significant (−0.099 [−0.220, +0.021]).
- **Content fixed.** In the ctrl arm no author is clearly positive with either embedder. Sonnet is *negative* with both.

Within the Claude family alone (K = 3), the pooled residual is not distinguishable from zero in any arm with either embedder, for example −0.009 [−0.058, +0.038] on #0 and −0.007 [−0.056, +0.040] on #1 free with e5. The pooled value hides one exception: on paraphrases, Sonnet is positive with both (+0.100 [+0.007, +0.193] and +0.127 [+0.027, +0.220]).

### 4.4 Control: queries that do not come from the note

A recall query is written from the note it has to find, so some overlap is built in. On task #0 we also have queries written from the shared *source*. They carry the author's voice without being derived from the author's note.

| Roster, K = 3, chance 0.333 | e5 | nomic | BM25 | e5 residual | nomic residual |
|---|---:|---:|---:|---:|---:|
| `claude` | 0.324 [0.291, 0.358] | 0.358 [0.324, 0.391] | 0.353 [0.318, 0.389] | −0.029 [−0.069, +0.013] | +0.004 [−0.038, +0.047] |
| `core_local` | 0.373 [0.336, 0.411] | 0.407 [0.367, 0.449] | 0.384 [0.342, 0.424] | −0.011 [−0.062, +0.040] | +0.022 [−0.029, +0.073] |

Self-pick falls to chance for Claude and to just above chance for the local models, and no pooled residual remains. Among single authors only Qwen keeps a positive residual, and only with nomic (+0.113 [+0.020, +0.207]). Most of the self-recall effect on this task therefore comes from deriving the query from the note. This is also how a real memory is used, so the raw rate is meaningful, but it is not a measure of voice.

### 4.5 Matching the register is rewarded lexically

K = 4, chance 0.25, pooled over the three Claude models and four registers:

| Scorer | #0 paraphrase | #1 summarization |
|---|---:|---:|
| e5 | 0.492 [0.473, 0.511] | 0.673 [0.651, 0.694] |
| nomic | 0.470 [0.453, 0.487] | 0.687 [0.663, 0.710] |
| BM25 | 0.548 [0.528, 0.568] | 0.746 [0.726, 0.766] |
| e5 residual | **−0.056 [−0.081, −0.032]** | **−0.073 [−0.098, −0.049]** |
| nomic residual | **−0.078 [−0.101, −0.054]** | **−0.059 [−0.082, −0.037]** |

A query does find the note in its own register, but a keyword index finds it more often. Both embedders discount the match, on both tasks. By register, e5 / BM25:

| Register | #0 | #1 |
|---|---:|---:|
| formal | 0.711 / 0.700 | 0.716 / 0.740 |
| casual | 0.369 / 0.336 | 0.502 / 0.636 |
| terse | 0.251 / 0.436 | 0.651 / 0.747 |
| franglais | 0.636 / 0.720 | 0.822 / 0.862 |

The two columns use different queries: on #0 they were written from the source, on #1 from the author's own note. Compare the sign and size of the residuals, not the raw rates.

### 4.6 Human questions prefer human notes, for lexical reasons

K = 4, chance 0.25:

| Scorer | #0 paraphrase | #1 free |
|---|---:|---:|
| e5 | 0.353 [0.280, 0.433] | 0.460 [0.380, 0.540] |
| nomic | 0.273 [0.207, 0.347] | 0.353 [0.280, 0.427] |
| BM25 | 0.567 [0.487, 0.647] | 0.580 [0.500, 0.660] |
| e5 residual | **−0.213 [−0.313, −0.113]** | **−0.120 [−0.213, −0.027]** |
| nomic residual | **−0.293 [−0.387, −0.200]** | **−0.227 [−0.313, −0.140]** |

BM25 picks the human note more than half the time. The embedders do so far less, and nomic is at chance on #0. We find no semantic bonus for human authorship.

### 4.7 Model size

In the Qwen 2.5 ladder (K = 5, chance 0.20), e5 self-pick has no clear trend with size on paraphrases (r = −0.04 against log parameters). On free summaries it tends to rise (r = +0.60). The 0.5B model tends to copy its source rather than summarize it ([decision record 0004](../docs/decisions/0004-multi-dataset-engine.md)). Without it, r is +0.72 for e5, +0.60 for nomic and +0.37 for BM25, so the keyword score rises too. These correlations rest on four or five points and are descriptive only.

One result here qualifies Section 4.3. Qwen 2.5 3B has a positive residual in every condition, including ctrl:

| Qwen 2.5 3B residual | #0 | #1 free | #1 ctrl |
|---|---:|---:|---:|
| e5 | **+0.240 [+0.153, +0.327]** | **+0.153 [+0.053, +0.247]** | **+0.180 [+0.087, +0.273]** |
| nomic | **+0.173 [+0.080, +0.267]** | **+0.173 [+0.087, +0.260]** | **+0.140 [+0.047, +0.233]** |

A semantic residual can therefore survive both compression and fixed content for a particular model in a particular field. It is not a general property of models.

### 4.8 Stylometry

We also measured style without any embedder, as a distance over function words, punctuation, sentence length and similar features.

| Mean distance between authors | #0 | #1 free |
|---|---:|---:|
| within Claude | 7.09 | 8.99 |
| within local models | 8.52 | 9.21 |
| difference | −1.43 | −0.23 |

The Claude models write more like each other than the local models do. The gap narrows by 84% when they summarize, which suggests that part of the similarity comes from the paraphrase task itself. Another part, on paraphrases, comes from the tool that generated the Claude notes (Section 4.10).

### 4.9 Can a matching tone hide the right note?

The tests above ask whether voice helps. A memory system should also worry about the reverse: a *wrong* note in the query's tone outranking the right note in another tone. On task #0, the correct note (default tone) competes with N notes about other facts, written either in the query's tone or in the default tone. The table shows the loss in top-1 accuracy caused by the matching tone.

| N | e5, random facts | e5, nearest facts | BM25, random facts | BM25, nearest facts |
|---:|---:|---:|---:|---:|
| 1 | 0.000 | 0.007 | 0.080 | 0.094 |
| 5 | 0.001 | 0.009 | 0.058 | 0.075 |
| 21 | 0.004 | 0.010 | 0.039 | 0.047 |

With e5 the correct note still ranks first at least 99% of the time, even against the 21 nearest facts. On average the query has a cosine of 0.909 with the correct note and 0.819 with the best decoy. BM25 loses 4 to 9 points. This test was run on task #0 with e5 and BM25 only, and the table gives point estimates without intervals.

### 4.10 Control: Claude without Claude Code

The Claude notes were generated by Claude Code subagents. Each request therefore also carried a system prompt, tool definitions and a list of skills, the same for the three models. That shared context could make the Claude models sound alike and hide a difference between them. We regenerated the natural-voice notes and recall queries through the Anthropic API with the same model versions and no system prompt or tools, then repeated the within-Claude comparison (K = 3). Differences are paired by fact.

| Residual, within Claude | Claude Code | API | difference |
|---|---:|---:|---:|
| #0, e5 | −0.009 [−0.058, +0.038] | −0.009 [−0.053, +0.036] | +0.000 [−0.060, +0.062] |
| #0, nomic | +0.022 [−0.024, +0.069] | +0.020 [−0.024, +0.062] | −0.002 [−0.062, +0.058] |
| #1 free, e5 | −0.007 [−0.056, +0.040] | +0.013 [−0.029, +0.058] | +0.020 [−0.047, +0.089] |
| #1 free, nomic | −0.004 [−0.049, +0.040] | +0.011 [−0.036, +0.058] | +0.016 [−0.051, +0.083] |
| #1 ctrl, e5 | −0.013 [−0.063, +0.036] | −0.007 [−0.054, +0.038] | +0.007 [−0.060, +0.074] |
| #1 ctrl, nomic | +0.004 [−0.047, +0.056] | +0.007 [−0.038, +0.051] | +0.002 [−0.063, +0.065] |

**The null within the Claude family is not produced by the harness.** The pooled residual stays at zero without it, and the intervals exclude a shift larger than about 0.09. None of the 36 residual differences we computed, per author and in the six-author roster included, is distinguishable from zero. Which Claude model wins a given competition does move: in the ctrl arm Sonnet's self-pick rises by 0.14 with e5 and 0.20 with BM25, and Opus's falls by 0.17 with BM25. Words and embeddings move together, so the residual does not.

**Part of the shared style does come from it.** On paraphrases the mean style distance between Claude models rises from 7.09 to 7.94 (+0.85 [+0.43, +1.30]), which closes a little over half of the gap with the local models (8.52). On summaries nothing changes (8.98 and 8.88, −0.10 [−0.45, +0.25]).

The control is close, not perfect. The prompts are identical for #0 and for Opus on #1. Haiku and Sonnet had fetched their #1 sources with a shell command, so here the source is pasted into the prompt. Answers are returned as structured output instead of a tool call. Temperature could not be fixed because Opus 4.8 and Sonnet 5 reject the parameter, and the reasoning effort of the original runs was recorded only for Opus on #1. Each version is one generation, and the #0 notes of a model come from a single request, so the style difference could partly be variation between requests. The imposed registers were not regenerated for all three models.

### 4.11 Newer Claude models

The study used Opus 4.8, Sonnet 5 and Haiku 4.5. We repeated the within-Claude comparison with their successors, Opus 5.5, Sonnet 5.5 and Haiku 5.5, through the API as in Section 4.10. Each model received the prompt and effort setting of the model it replaces. Haiku 4.5 has no effort setting, so Haiku 5.5 ran at the `high` setting used for Sonnet. Both rosters have K = 3 and use the same facts. The previous models' notes are the API notes of Section 4.10. On #1 they are compared here on all 150 facts, against 149 in Section 4.10, so their values differ slightly between the two tables.

| | previous models | newer models | difference |
|---|---:|---:|---:|
| #0, self-pick e5 | 0.436 | 0.384 | −0.051 [−0.100, +0.000] |
| #0, residual e5 | −0.009 [−0.053, +0.036] | −0.007 [−0.044, +0.031] | +0.002 [−0.058, +0.060] |
| #0, residual nomic | +0.020 [−0.024, +0.062] | −0.011 [−0.053, +0.027] | −0.031 [−0.091, +0.029] |
| #1 free, self-pick e5 | 0.578 | 0.513 | −0.064 [−0.120, −0.009] |
| #1 free, residual e5 | +0.016 [−0.027, +0.060] | −0.004 [−0.053, +0.044] | −0.020 [−0.087, +0.044] |
| #1 free, residual nomic | +0.013 [−0.033, +0.060] | +0.011 [−0.038, +0.060] | −0.002 [−0.062, +0.060] |
| #1 ctrl, self-pick e5 | 0.476 | 0.467 | −0.009 [−0.064, +0.051] |
| #1 ctrl, residual e5 | −0.011 [−0.060, +0.036] | +0.024 [−0.022, +0.073] | +0.036 [−0.029, +0.102] |
| #1 ctrl, residual nomic | +0.004 [−0.040, +0.049] | −0.029 [−0.073, +0.016] | −0.033 [−0.098, +0.029] |

**The pooled result carries over.** The residual of the newer models is not distinguishable from zero in any arm with either embedder, and adding Claude Fable 5.2 as a fourth author (K = 4) does not change that. Single models still differ, and not in a stable way. In the ctrl arm Sonnet 5.5 is positive with e5 (+0.127 [+0.033, +0.220]) where Sonnet 5 was negative (−0.133 [−0.213, −0.053]), and Haiku 5.5 is negative with nomic (−0.153 [−0.247, −0.060]). A model's residual on one task does not predict that of its successor.

**The newer models are harder to tell apart.** Their mean style distance is 5.23 on paraphrases, against 7.94 for the previous models (−2.71 [−3.20, −2.24]), and 8.02 against 8.90 on free summaries (−0.88 [−1.33, −0.43]). Part of this is visible in simple measures. On paraphrases the three newer models write notes of nearly the same length (48 to 49 words, against 24 to 51). Sonnet 5.5 and Haiku 5.5 also stay closer to the source: 44% of their four-word sequences are copied from it, against 15% and 17% for their predecessors, while Opus went the other way, from 54% to 31%.

These are again single generations, and they were not judged for fidelity.

## 5. Discussion

**What the advantage is made of.** Models do find their own notes more easily, and the effect is large for summaries. Most of it is vocabulary: BM25 sees the same rise, and on paraphrases the effect largely disappears when the query is not derived from the note.

**What remains.** A small semantic residual exists. It replicates with both embedders on paraphrases (about +0.06 in the local roster), it is carried by a few models, and it does not measurably grow when notes become real summaries. On free summaries its detection depends on the embedder. A study limited to e5, as ours was at first, would have concluded that it disappears.

**What embedders discount.** Registers and human authorship leave a clear trace in the words, and both embedders give it less weight than BM25 does. That is what one would expect from models trained to look past phrasing.

**For memory systems.**

- Testing retrieval with queries that the same model wrote from its notes can overstate performance, because part of the match is built into how the query was made.
- Voice is a weak lever with an embedding retriever. A keyword retriever benefits more from shared wording, and it is also more exposed to wrong notes in the right tone.
- Content drift deserves more attention than voice. Two of the three small local models had about a quarter of their summaries judged unfaithful.

We did not test whether changing the author model harms an existing memory. The results suggest that the risk would be mainly lexical, but that experiment remains to be done.

## 6. Limitations

1. **Queries are derived from notes.** Self-pick rates combine voice with derivation (Section 4.4). Subtracting BM25 removes the word-level part of the derivation, not necessarily all of it.
2. **Two small embedders.** Both are compact models, and they already disagree on one condition. Larger retrievers may behave differently. The model card of `nomic-embed-text` v1.5 lists English only, so its franglais results are less informative. It also lists StackExchange among its training data, the origin of task #1, which could contribute to the disagreement.
3. **Fixed content is an approximation.** The entities and numbers in the local models' free summaries overlap little (mean Jaccard 0.234), and only slightly more in ctrl (0.289). The ctrl arm reduces content selection but does not remove it.
4. **Incomplete fidelity judgments.** Opus on #1, the ctrl arm, and the local models on #0 were not judged. That paraphrases are nearly drift-free is measured for Claude only.
5. **Two tasks, not a curve.** The tasks differ in domain and source as well as in compression.
6. **Many comparisons.** Results on single authors are uncorrected. The consistent patterns carry more weight than any one interval.
7. **Claude notes came from one harness.** They were generated through Claude Code. The control in Section 4.10 finds no effect on the residuals, but part of the stylistic homogeneity on paraphrases comes from it. The imposed registers were not checked.
8. **The human note is not a matched condition.** It is the dataset's own text, not a human following the same instructions.
9. **One generation per note.** The bootstrap covers variation between facts, not between repeated generations.
10. **Departures from the preregistration.** The [preregistration](../design/preregistration.md) was a draft that planned neutral fact skeletons and retrieval from a distractor pool. The study moved to public datasets and same-content competition after the first audits, so the results should be read as exploratory. The planned mixed-effects model, feature ablation and migration test were not run.

## 7. Reproducibility

All notes, recall queries and judgments are committed. The 150 MS MARCO passages are referenced by identifier and rebuilt by a script that checks each one against a hash. Generation is not deterministic, so the corpus is the reference and the analysis reproduces from it.

| Step | Command | Output |
|---|---|---|
| Install | `pip install -r requirements.txt` | |
| Fetch the MS MARCO passages | `python scripts/fetch_msmarco.py` | `corpus/public/passages.jsonl` |
| Main ledger | `python scripts/analyze.py msmarco`, then `python scripts/analyze.py answersumm` | `results/metrics.jsonl`, `results/answersumm/metrics.jsonl` |
| Relation between tasks | `python scripts/cross_dataset.py` | `results/cross_dataset.md` |
| Second embedder, clustered intervals, contrasts | `python scripts/robustness.py` (needs Ollama with `nomic-embed-text`) | `results/robustness.md`, `results/robustness.jsonl` |
| Tone as a hazard | `python scripts/analysis_interference.py` | `results/analysis_interference.json` |
| Harness control | `python scripts/harness_control.py` | `results/harness_control.md`, `results/harness_control.jsonl` |
| Newer Claude models | `python scripts/newer_models.py` | `results/newer_models.md`, `results/newer_models.jsonl` |

For this version, all 238 existing rows of the two ledgers were recomputed from the committed corpus and matched. The design went through three adversarial audits, recorded in [`docs/decisions/`](../docs/decisions/). Commit hashes cited in the drafts and ledgers changed in December 2026; [`paper/README.md`](README.md) gives the new ones. The repository root and the e5 cache path are constants at the top of `scripts/englib.py`.

**Data terms.** MS MARCO is provided for non-commercial research. AnswerSumm is distributed under CC BY-SA 4.0 and derives from StackExchange. See [`corpus/README.md`](../corpus/README.md).

## References

1. A. Sinha, P. R. Mall, D. Roy. *Exploring the Nexus Between Retrievability and Query Generation Strategies.* ECIR 2024. [arXiv:2404.09473](https://arxiv.org/abs/2404.09473)
2. Z. Hussain, K. Nielbo. *The Coverage Illusion: From Pre-retrieval Routing Failure to Post-retrieval Cascades in a Production RAG System.* 2026. [arXiv:2605.27220](https://arxiv.org/abs/2605.27220)
3. R. Brochier, A. Guille, B. Rothan, J. Velcin. *Impact of the Query Set on the Evaluation of Expert Finding Systems.* 2018. [arXiv:1806.10813](https://arxiv.org/abs/1806.10813)
4. A. Panickssery, S. R. Bowman, S. Feng. *LLM Evaluators Recognize and Favor Their Own Generations.* 2024. [arXiv:2404.13076](https://arxiv.org/abs/2404.13076)
5. Y.-S. Chen et al. *LLMs are Biased Evaluators But Not Biased for Retrieval Augmented Generation.* Findings of ACL 2025. [arXiv:2410.20833](https://arxiv.org/abs/2410.20833)
6. A. Abolghasemi et al. *Evaluation of Attribution Bias in Generator-Aware Retrieval-Augmented Large Language Models.* Findings of ACL 2025. [arXiv:2410.12380](https://arxiv.org/abs/2410.12380)
7. M. Vargas et al. *Understanding Generative AI Content with Embedding Models.* 2024. [arXiv:2408.10437](https://arxiv.org/abs/2408.10437)
8. J. Li, X. Wan. *Who Writes What: Unveiling the Impact of Author Roles on AI-generated Text Detection.* 2025. [arXiv:2502.12611](https://arxiv.org/abs/2502.12611)
9. X. Zhao et al. *LMEB: Long-horizon Memory Embedding Benchmark.* 2026. [arXiv:2603.12572](https://arxiv.org/abs/2603.12572)
10. Q. Tang et al. *Self-Retrieval: End-to-End Information Retrieval with One Large Language Model.* 2024. [arXiv:2403.00801](https://arxiv.org/abs/2403.00801)
11. L. Wang et al. *Multilingual E5 Text Embeddings: A Technical Report.* 2024. [arXiv:2402.05672](https://arxiv.org/abs/2402.05672)
12. Z. Nussbaum, J. X. Morris, B. Duderstadt, A. Mulyar. *Nomic Embed: Training a Reproducible Long Context Text Embedder.* 2024. [arXiv:2402.01613](https://arxiv.org/abs/2402.01613)
13. P. Bajaj et al. *MS MARCO: A Human Generated MAchine Reading COmprehension Dataset.* 2016. [arXiv:1611.09268](https://arxiv.org/abs/1611.09268)
14. A. R. Fabbri et al. *AnswerSumm: A Manually-Curated Dataset and Pipeline for Answer Summarization.* 2021. [arXiv:2111.06474](https://arxiv.org/abs/2111.06474)

---

## Appendix A. Full ledger tables

These tables come from `PAPER_bare.md` and the metric ledgers (`results/metrics.jsonl`, `results/answersumm/metrics.jsonl`). They cover e5 and BM25; the nomic results are in `results/robustness.md`. Unless a column says otherwise, brackets are 95% bootstrap intervals with 10,000 resamples of the *trials* behind each row. For a single author a trial is a fact. For pooled values a trial is one author on one fact, so these intervals differ slightly from the main text, which resamples whole facts.

### A.1 Dataset 1 — #0, MS MARCO paraphrase

Source: MS MARCO passages, median 63 words, 150 facts. Task: each author rewrote every passage as a note (paraphrase, 1 to 2× compression). Single arm: `default`.

#### A.1.1 Self-recall

Each author writes a recall query from its own note; the K same-content notes compete; the value is the rate at which the query ranks its own note first (chance 1/K). Roster `all` = six authors, K = 6, chance 0.1667. Arm: `default`.

| Author | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| opus | 0.1933 [0.1333, 0.2600] | 0.1467 [0.0933, 0.2067] | 0.0467 [−0.0333, 0.1267] | 150 |
| sonnet | 0.1933 [0.1333, 0.2600] | 0.1533 [0.1000, 0.2133] | 0.0400 [−0.0333, 0.1133] | 150 |
| haiku | 0.4067 [0.3267, 0.4867] | 0.5867 [0.5067, 0.6667] | −0.1800 [−0.2800, −0.0800] | 150 |
| llama | 0.3267 [0.2533, 0.4000] | 0.2200 [0.1533, 0.2867] | 0.1067 [0.0133, 0.2000] | 150 |
| qwen | 0.3800 [0.3000, 0.4600] | 0.1733 [0.1133, 0.2333] | 0.2067 [0.1267, 0.2867] | 150 |
| gemma | 0.3000 [0.2267, 0.3733] | 0.2267 [0.1600, 0.2933] | 0.0733 [−0.0133, 0.1600] | 150 |
| **pooled** | **0.3000 [0.2700, 0.3300]** | **0.2511 [0.2233, 0.2800]** | **0.0489 [0.0122, 0.0844]** | **900** |

| Roster, K = 3, chance 0.3333 | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| core_local (pooled) | 0.4978 [0.4533, 0.5444] | 0.4356 [0.3911, 0.4822] | 0.0622 [0.0022, 0.1200] | 450 |
| claude (pooled) | 0.4333 [0.3889, 0.4778] | 0.4422 [0.3956, 0.4889] | −0.0089 [−0.0667, 0.0467] | 450 |

Pooled six-author e5 self-pick is 0.3000 [0.2700, 0.3300] against chance 0.1667; the pooled residual is +0.0489.

#### A.1.2 Tone alignment

A register-X recall query competes among the four register notes of the same fact (K = 4, chance 0.25); the value is the rate at which it ranks the register-X note first (ledger subject `pooled`, query_type = passage).

| Scorer | Value [95% CI] | n |
|---|---:|---:|
| e5 | 0.4917 [0.4689, 0.5144] | 1800 |
| BM25 | 0.5478 [0.5250, 0.5711] | 1800 |
| residual (e5 - BM25) | −0.0561 [−0.0811, −0.0306] | 1800 |

The residual is −0.0561 [−0.0811, −0.0306].

#### A.1.3 Authorship

The human note and the three core_local notes for the same fact compete (K = 4, chance 0.25); the human-written query picks; the value is the rate at which the human note ranks first (subject `human_pick`). Arm: `default`.

| Scorer | Value [95% CI] | n |
|---|---:|---:|
| e5 | 0.3533 [0.2800, 0.4333] | 150 |
| BM25 | 0.5667 [0.4867, 0.6467] | 150 |
| residual (e5 - BM25) | −0.2133 [−0.3133, −0.1133] | 150 |

The residual is −0.2133 [−0.3133, −0.1133].

#### A.1.4 Stylometry

Surface-style z-distance between two authors' notes for the same fact (scorer `z_distance`, subject `mean`); sd is the ledger's per-roster standard deviation. Arm: `default`.

| Roster | Mean z-distance [normal 95% CI] | sd | n |
|---|---:|---:|---:|
| within_claude_default | 7.0901 [6.7841, 7.3960] | 3.3110 | 450 |
| within_local_default | 8.5238 [8.1295, 8.9182] | 4.2680 | 450 |
| cross_family_default | 8.4391 [7.9643, 8.9139] | 4.1960 | 300 |

#### A.1.5 Size ladder

The five qwen2.5 sizes (0.5–14B) compete on the same fact (K = 5, chance 0.20); the value is each size's self-pick rate. The trend row is the Pearson r of self-pick against log(params); the ledger stores it as a point value over n = 5 sizes. Arm: `default`.

| Subject (K = 5, chance 0.20) | e5 | BM25 | n |
|---|---:|---:|---:|
| qwen2.5 0.5b | 0.4667 [0.3867, 0.5467] | 0.5000 [0.4200, 0.5800] | 150 |
| qwen2.5 1.5b | 0.5200 [0.4400, 0.6000] | 0.3467 [0.2733, 0.4267] | 150 |
| qwen2.5 3b | 0.5067 [0.4267, 0.5867] | 0.2667 [0.2000, 0.3400] | 150 |
| qwen2.5 7b | 0.4533 [0.3733, 0.5333] | 0.3933 [0.3133, 0.4733] | 150 |
| qwen2.5 14b | 0.4933 [0.4133, 0.5733] | 0.3867 [0.3067, 0.4667] | 150 |
| **trend: Pearson r vs log(params)** | **−0.0355** | **−0.3873** | **5** |

#### A.1.6 Compression

source is the median source length in words; note words is each author's median note length; ratio = source ÷ note. Arm: `default`.

| Author | Note words, median [quartiles] | Ratio, source ÷ note [quartiles] | n |
|---|---:|---:|---:|
| source (median words) | 63 [47.25, 81] | — | 150 |
| human | 63 [47.25, 81] | 1.0000 [1.0000, 1.0000] | 150 |
| opus | 51.5 [41.25, 64.75] | 1.1788 [1.1024, 1.2925] | 150 |
| sonnet | 41 [34, 50] | 1.5000 [1.3407, 1.7051] | 150 |
| haiku | 29 [23, 35.75] | 2.1342 [1.7943, 2.6818] | 150 |
| llama | 31 [24, 37.75] | 2.0000 [1.6099, 2.5681] | 150 |
| qwen | 45 [40, 54] | 1.3735 [1.1550, 1.5870] | 150 |
| gemma | 41 [32, 47] | 1.5298 [1.3352, 1.8291] | 150 |

### A.2 Dataset 2 — #1, AnswerSumm summarization

Source: AnswerSumm StackExchange threads, median 731 words, 150 facts. Task: each author summarized every thread to ~50 words (11 to 15× compression). Two arms: `free` (from the source) and `ctrl` (from a shared neutral key-point list). Sections A.2.1 to A.2.6 use arm `free` and mirror A.1.1 to A.1.6; Sections A.2.7 to A.2.10 are Dataset-2-only measurements.

#### A.2.1 Self-recall

Each author writes a recall query from its own note; the K same-content notes compete; the value is the rate at which the query ranks its own note first (chance 1/K). Roster `all` = six authors, K = 6, chance 0.1667. Arm: `free`.

| Author | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| opus | 0.4161 [0.3356, 0.4966] | 0.4094 [0.3356, 0.4899] | 0.0067 [−0.0872, 0.1007] | 149 |
| sonnet | 0.3624 [0.2886, 0.4430] | 0.4094 [0.3356, 0.4899] | −0.0470 [−0.1477, 0.0537] | 149 |
| haiku | 0.3960 [0.3154, 0.4765] | 0.4295 [0.3490, 0.5101] | −0.0336 [−0.1275, 0.0537] | 149 |
| llama | 0.5638 [0.4832, 0.6376] | 0.5235 [0.4430, 0.6040] | 0.0403 [−0.0604, 0.1409] | 149 |
| qwen | 0.6309 [0.5503, 0.7114] | 0.6309 [0.5503, 0.7047] | 0.0000 [−0.0805, 0.0805] | 149 |
| gemma | 0.6779 [0.6040, 0.7517] | 0.6309 [0.5503, 0.7047] | 0.0470 [−0.0403, 0.1342] | 149 |
| **pooled** | **0.5078 [0.4754, 0.5403]** | **0.5056 [0.4732, 0.5380]** | **0.0022 [−0.0358, 0.0403]** | **894** |

| Roster, K = 3, chance 0.3333 | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| core_local (pooled) | 0.7511 [0.7111, 0.7911] | 0.7067 [0.6644, 0.7489] | 0.0444 [−0.0022, 0.0889] | 450 |
| claude (pooled) | 0.5705 [0.5235, 0.6174] | 0.5772 [0.5324, 0.6242] | −0.0067 [−0.0626, 0.0492] | 447 |

Pooled six-author e5 self-pick is 0.5078 [0.4754, 0.5403] against chance 0.1667; the pooled residual is +0.0022.

#### A.2.2 Tone alignment

A register-X recall query competes among the four register notes of the same fact (K = 4, chance 0.25); the value is the rate at which it ranks the register-X note first (ledger subject `pooled`, query_type = recall).

| Scorer | Value [95% CI] | n |
|---|---:|---:|
| e5 | 0.6728 [0.6511, 0.6944] | 1800 |
| BM25 | 0.7461 [0.7261, 0.7661] | 1800 |
| residual (e5 - BM25) | −0.0733 [−0.0983, −0.0489] | 1800 |

The residual is −0.0733 [−0.0983, −0.0489].

#### A.2.3 Authorship

The human note and the three core_local notes for the same fact compete (K = 4, chance 0.25); the human-written query picks; the value is the rate at which the human note ranks first (subject `human_pick`). Arm: `free`.

| Scorer | Value [95% CI] | n |
|---|---:|---:|
| e5 | 0.4600 [0.3800, 0.5400] | 150 |
| BM25 | 0.5800 [0.5000, 0.6600] | 150 |
| residual (e5 - BM25) | −0.1200 [−0.2133, −0.0333] | 150 |

The residual is −0.1200 [−0.2133, −0.0333].

#### A.2.4 Stylometry

Surface-style z-distance between two authors' notes for the same fact (scorer `z_distance`, subject `mean`); sd is the ledger's per-roster standard deviation. Arm: `free`.

| Roster | Mean z-distance [normal 95% CI] | sd | n |
|---|---:|---:|---:|
| within_claude_default | 8.9858 [8.7246, 9.2470] | 2.8200 | 448 |
| within_local_default | 9.2127 [8.9450, 9.4805] | 2.8980 | 450 |
| cross_family_default | 9.9862 [9.5967, 10.3757] | 3.4420 | 300 |

#### A.2.5 Size ladder

The five qwen2.5 sizes (0.5–14B) compete on the same fact (K = 5, chance 0.20); the value is each size's self-pick rate. The trend row is the Pearson r of self-pick against log(params); the ledger stores it as a point value over n = 5 sizes. Arm: `free`.

| Subject (K = 5, chance 0.20) | e5 | BM25 | n |
|---|---:|---:|---:|
| qwen2.5 0.5b | 0.5867 [0.5067, 0.6667] | 0.6600 [0.5867, 0.7333] | 150 |
| qwen2.5 1.5b | 0.6000 [0.5200, 0.6800] | 0.5667 [0.4867, 0.6467] | 150 |
| qwen2.5 3b | 0.5067 [0.4267, 0.5867] | 0.3533 [0.2800, 0.4333] | 150 |
| qwen2.5 7b | 0.6667 [0.5933, 0.7400] | 0.5667 [0.4867, 0.6467] | 150 |
| qwen2.5 14b | 0.7000 [0.6267, 0.7733] | 0.5933 [0.5133, 0.6733] | 150 |
| **trend: Pearson r vs log(params)** | **0.6017** | **−0.2131** | **5** |

#### A.2.6 Compression

source is the median source length in words; note words is each author's median note length; ratio = source ÷ note. Arm: `free`.

| Author | Note words, median [quartiles] | Ratio, source ÷ note [quartiles] | n |
|---|---:|---:|---:|
| source (median words) | 731 [587, 912.75] | — | 150 |
| human | 85 [58.25, 114.75] | 8.2146 [6.5522, 12.0200] | 150 |
| opus | 54 [51, 56] | 13.6595 [10.9637, 17.3790] | 150 |
| sonnet | 65 [62, 73] | 11.1207 [8.5806, 13.4545] | 149 |
| haiku | 50 [46, 53.75] | 15.0100 [11.7849, 18.0767] | 150 |
| llama | 56 [51, 64] | 13.0235 [10.1102, 15.9745] | 150 |
| qwen | 66 [58, 73] | 11.3358 [8.8726, 13.6477] | 150 |
| gemma | 51 [47.25, 55] | 14.4819 [11.5885, 18.0000] | 150 |

#### A.2.7 Fidelity gate *(Dataset 2 only)*

self_recall_gated repeats the core_local K = 3 free-arm self-recall after dropping every fact where any competitor's note is fidelity-flagged unfaithful: 76 facts kept, 74 dropped (subject `pooled`).

| Condition (core_local, free, K = 3, pooled) | e5 | BM25 | Residual (e5 - BM25) | Facts | n |
|---|---:|---:|---:|---:|---:|
| ungated | 0.7511 [0.7111, 0.7911] | 0.7067 [0.6644, 0.7489] | 0.0444 [−0.0022, 0.0889] | 150 | 450 |
| gated (fidelity-clean facts only) | 0.6974 [0.6360, 0.7544] | 0.6667 [0.6053, 0.7281] | 0.0307 [−0.0351, 0.0965] | 76 (74 dropped) | 228 |
| **gated - ungated** | **−0.0537** | **−0.0400** | **−0.0137** | — | — |

#### A.2.8 Per-author fidelity *(Dataset 2 only)*

Faithful-rate per author on the free arm, from the per-note verdicts in `results/answersumm/fidelity.jsonl` (149 notes judged per author). The file contains rows for five authors; Opus was not judged.

| Author | Faithful rate | Faithful / notes judged |
|---|---:|---:|
| sonnet | 0.9732 | 145 / 149 |
| haiku | 0.9463 | 141 / 149 |
| llama | 0.7315 | 109 / 149 |
| qwen | 0.7248 | 108 / 149 |
| gemma | 0.9195 | 137 / 149 |
| **pooled** | **0.8591** | **640 / 745** |

#### A.2.9 Ctrl-arm self-recall *(Dataset 2 only)*

The same self-recall measurement as A.2.1, on arm `ctrl` (notes written from a shared neutral key-point list instead of the source).

| Author | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| opus | 0.3154 [0.2416, 0.3893] | 0.3490 [0.2752, 0.4228] | −0.0336 [−0.1342, 0.0671] | 149 |
| sonnet | 0.2752 [0.2013, 0.3490] | 0.4094 [0.3289, 0.4899] | −0.1342 [−0.2215, −0.0470] | 149 |
| haiku | 0.4631 [0.3826, 0.5436] | 0.4027 [0.3289, 0.4832] | 0.0604 [−0.0403, 0.1611] | 149 |
| llama | 0.5705 [0.4899, 0.6510] | 0.4899 [0.4094, 0.5705] | 0.0805 [−0.0134, 0.1745] | 149 |
| qwen | 0.6040 [0.5235, 0.6846] | 0.6779 [0.6040, 0.7517] | −0.0738 [−0.1745, 0.0268] | 149 |
| gemma | 0.6174 [0.5369, 0.6913] | 0.5503 [0.4698, 0.6309] | 0.0671 [−0.0201, 0.1477] | 149 |
| **pooled** | **0.4743 [0.4418, 0.5078]** | **0.4799 [0.4474, 0.5123]** | **−0.0056 [−0.0459, 0.0347]** | **894** |

| Roster, K = 3, chance 0.3333 | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| core_local (pooled) | 0.7356 [0.6956, 0.7756] | 0.7067 [0.6644, 0.7489] | 0.0289 [−0.0200, 0.0778] | 450 |
| claude (pooled) | 0.4944 [0.4497, 0.5391] | 0.5078 [0.4609, 0.5526] | −0.0134 [−0.0716, 0.0470] | 447 |

#### A.2.10 Content divergence *(Dataset 2 only)*

Entity/number Jaccard overlap across the three core_local notes for the same fact, per arm (scorer `jaccard`, subject `mean`).

| Arm | Jaccard mean [2.5 to 97.5 percentile of facts] | n |
|---|---:|---:|
| free | 0.2339 [0.0000, 0.5626] | 150 |
| ctrl | 0.2892 [0.0000, 0.6206] | 150 |

### A.3 The two datasets in relation

Comparison rule: self-pick is compared only at matched competition size — roster core_local, K = 3; Dataset 1 arm `default` ↔ Dataset 2 arm `free`. Δ is computed as the #1 value minus the #0 value.

#### A.3.1 Matched-K comparison (core_local, K = 3)

| Quantity (core_local, K = 3) | #0 default | #1 free | Δ (#1 - #0) |
|---|---:|---:|---:|
| source length (median words) | 63 | 731 | +668 |
| e5 self-pick | 0.4978 [0.4533, 0.5444] | 0.7511 [0.7111, 0.7911] | +0.2533 |
| BM25 self-pick | 0.4356 [0.3911, 0.4822] | 0.7067 [0.6644, 0.7489] | +0.2711 |
| residual (e5 - BM25) | 0.0622 [0.0022, 0.1200] | 0.0444 [−0.0022, 0.0889] | −0.0178 |
| e5 self-pick, fidelity-gated (#1 only) | — | 0.6974 [0.6360, 0.7544] | — |
| BM25 self-pick, fidelity-gated (#1 only) | — | 0.6667 [0.6053, 0.7281] | — |
| residual, fidelity-gated (#1 only) | — | 0.0307 [−0.0351, 0.0965] | — |

Fidelity-gated rows exist only for Dataset 2 (76 clean facts, n = 228).

#### A.3.2 Per-author residual, #0 `all` vs #1 `all` (K = 6)

Each author's residual (e5 - BM25) in the six-author competition, on both datasets, and the difference between them.

| Author (roster all, K = 6) | #0 default residual | #1 free residual | Δ (#1 - #0) |
|---|---:|---:|---:|
| opus | 0.0467 [−0.0333, 0.1267] | 0.0067 [−0.0872, 0.1007] | −0.0400 |
| sonnet | 0.0400 [−0.0333, 0.1133] | −0.0470 [−0.1477, 0.0537] | −0.0870 |
| haiku | −0.1800 [−0.2800, −0.0800] | −0.0336 [−0.1275, 0.0537] | +0.1464 |
| llama | 0.1067 [0.0133, 0.2000] | 0.0403 [−0.0604, 0.1409] | −0.0664 |
| qwen | 0.2067 [0.1267, 0.2867] | 0.0000 [−0.0805, 0.0805] | −0.2067 |
| gemma | 0.0733 [−0.0133, 0.1600] | 0.0470 [−0.0403, 0.1342] | −0.0263 |
| **pooled** | **0.0489 [0.0122, 0.0844]** | **0.0022 [−0.0358, 0.0403]** | **−0.0467** |

---

## Appendix B. Changes from the earlier drafts

The notes and queries are the same as in the July 2026 drafts, and every ledger row they relied on was recomputed and matched. What changed is the reading, the intervals, and some errors in the text.

| Earlier drafts | This version | Reason |
|---|---|---|
| The semantic residual "vanishes" or is "erased" under compression | It is small and does not measurably grow. Whether it is detectable in free summaries depends on the embedder | nomic finds a positive residual, and the direct contrast between tasks is not significant |
| The effect is null for every model under summarization | True for the six-author roster in the free arm with e5 | nomic: Qwen and Llama are positive in free. Ladder: Qwen 2.5 3B is positive in every arm. Sonnet is significantly negative in ctrl |
| Source-derived queries collapse self-pick to chance | True for Claude. The local models stay slightly above chance | The control had been quoted for Claude only |
| Content selection "did not fake a residual" | Open | Free and ctrl do not differ significantly, but the nomic residual is clear only in free |
| Paraphrases are drift-free | Measured for Claude only | The local models' paraphrases were never judged |
| Pooled intervals described as resampling facts | The main text resamples facts | The ledger resamples author-by-fact rows. No conclusion changes |
| `PAPER.md`: #1 residuals for Opus +0.000, Haiku −0.040, pooled 0.000 | +0.007, −0.034, +0.002 | They did not match the ledger |
| `PAPER_clean.md`: Claude fidelity 0.92 to 0.97 | 0.946 to 0.973, Opus not judged | 0.919 is Gemma's rate |
| `PAPER_bare.md`: brackets on compression and Jaccard labelled 95% CI | Labelled as ranges over facts | They are quartiles, and 2.5 to 97.5 percentiles |
| `cross_dataset.md`: correlations per fact −0.12, −0.12, +0.38 | −0.11, −0.09, +0.37 | Ties were ranked arbitrarily |
| No Opus compression row on #1 | 54 words, 13.7× | Computed for this version |
