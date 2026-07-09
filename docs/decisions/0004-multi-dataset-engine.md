# 0004 — Multi-dataset engine: metric inventory + architecture

**Status:** proposed (2026-07-08) · **Supersedes nothing; extends 0002/0003**

## Context

The current corpus is a *paraphrase* task over 1–3 sentence MS MARCO answers. The
passages are **24–109 words (median 60)**, so "summarizing" one barely compresses it —
models restate the passage near-verbatim and their compression *voice* never imprints.
This is the root of why every shape effect is faint (it is the §8.1 limitation, now
promoted to the main work).

**Directive (Emil, 2026-07-08).** Keep the current engine and corpus as **dataset #0
(baseline)**. Add **three summarization/rewrite datasets** (dialogue, news, wiki), and
re-run the *entire* analysis on each. Before building: **inventory every metric**, find
gaps, document how each is computed. Then build **one reliable, dataset-agnostic engine**
that stores the generation prompts, drives Ollama cleanly (one model resident at a time),
takes a per-dataset path/config, keeps each dataset cleanly separated, and runs the whole
pipeline reproducibly. Source the best-fitting data (check online first; Wikipedia as
fallback), run **one** dataset, and compare to baseline before doing all three.

This record: (1) the metric inventory, (2) the input-dependency map, (3) what the
summarization setting breaks or adds, (4) the engine, (5) the dataset plan.

---

## Part 1 — Metric inventory

Every effect is reported as **residual = e5 − BM25** with a **fact-level 10k bootstrap CI**;
the bare e5 number is never the claim. `[C]` = has a committed script; `[W]` = workflow.

| id | metric | definition (statistic) | § | source |
|----|--------|------------------------|---|--------|
| **M1** | Fidelity gate | blinded judge (Fable-5) scores each note for faithfulness to its source — over- and under-inclusion | 6.1 | `[W]` |
| **M2** | Corpus stats | counts; source/note lengths; **compression ratio** (source÷note) | 6.1 | ad-hoc |
| **M3** | Authorship (human vs AI) | human query self-pick of the human note vs an AI note, same content; residual | 6.2 | `[C]` quartet |
| **M4** | Cross-author retrieval matrix | rows=query-author × cols=note-author; **HIT@1 / HIT@5 / MRR** (e5); corpus = note-author's notes + hard-negative pool | 6.3 | `[C]` matrix_full A |
| **M5** | **Self-recall competition** (primary) | same-content notes compete; own-note **recall** query picks own note; per-model + pooled + K×K matrix; e5/BM25/residual | 6.4 | `[C]` analysis_selfrecall |
| **M6** | Tone alignment | tone-X query picks tone-X note among 4 registers; e5/BM25 | 6.4 | `[C]` quartet / matrix_full B |
| **M7** | Within-family author | opus/sonnet/haiku, same content, own query; e5/BM25 | 6.4 | `[C]` quartet |
| **M8** | Size ladder | Qwen2.5 0.5–14B self-recall residual + trend vs log-params | 6.4 | `[C]` analysis_size |
| **M9** | Tone interference (hazard) | correct note vs N tone-matched wrong decoys (random + topically-hard); gold@1 gap matched vs control; e5/BM25 | 6.5 | `[C]` analysis_interference |
| **M10** | Interference margins | e5 cosine structure (q·gold vs q·best-decoy) validating M9 difficulty | 6.5 | `[C]` interference_margins |
| **M11** | Stylometry | surface-style distance (function words, length, punctuation) within/cross author groups | 8.2 | `[C]` stylometry |

**Cross-cutting:** BM25 lexical control + 10k fact-level bootstrap CI on every residual (`BOOT_SEED` configurable; verified seed-invariant to ~0.007).

**Missing / deferred (tracked, not yet run):**
- **H4 migration cost** — re-author a note with model B, measure retrieval drop by a fixed query. Defined in §4, never run.
- **2nd embedder** (nomic) — robustness axis; is the Qwen/size effect e5-specific?
- **Generation test-retest** (gen-2) — re-generate the corpus with fresh sampling; is +0.207 stable to generation noise (not just fact resampling)? Teed up.
- **NEW — cross-dataset comparison** — the whole point of this record: every residual (M3–M11) compared across datasets #0–#3, plus a between-dataset test (does the effect *grow* under summarization vs paraphrase?).

---

## Part 2 — Input-dependency map

| data file | fields | feeds |
|-----------|--------|-------|
| `sources.jsonl` (was `passages.jsonl`) | fact_id, source_text, human_note, human_query? | all |
| `notes.jsonl` / `local_notes.jsonl` | author, condition, text | M3–M11 |
| `queries.jsonl` / `local_queries.jsonl` | passage-derived query | M4, M6, M7 |
| `claude_recall.jsonl` / `local_recall.jsonl` | own-note recall query | **M5, M8** |
| `hard_negatives.jsonl` | mined competitive negatives | M4 |

Authors currently: `human, opus, sonnet, haiku, llama3.2:3b, qwen3.5:4b, gemma4:e2b` (+ Qwen2.5 size ladder for M8). Conditions: `default, formal, casual, terse, franglais`.

---

## Part 3 — What the summarization setting changes

1. **Source ≫ note.** Sources run 200–800 words; the note is a **compressed summary** (~40–70 w). `NOTE_SYS` becomes a summarization prompt (read → keep what matters → write in your voice). This is where compression-voice finally has room.
2. **Human note = the dataset's reference summary** — free, exactly as MS MARCO's passage doubled as the human note. Real human text on one side at no cost.
3. **Human query = GAP.** Summarization datasets carry no queries. Options: **(a)** drop the human-query arms (M3, human row/col of M4); **(b)** derive a natural query from the source's title/headline; **(c)** synthesize one. **Decision needed** — recommend (b) where a title exists, else mark N/A and keep all AI arms (M5 self-recall, the primary, does **not** need a human query).
4. **Hard negatives (M4) re-mined** from each dataset's own notes.
5. **Fidelity (M1) re-run** per dataset (faithfulness now = coverage of key points + no hallucination, a harder bar than paraphrase).
6. **Content-matching loosens** — summaries select different facts, so "content fixed" is weaker than in the paraphrase setting. Mitigate with **topic-focused sources** + a **fixed summary length**; measure and report the residual selection variance (an honest new limitation, not a hidden one).

---

## Part 4 — Engine architecture

```
datasets/<name>/config.json     # source spec · prompts (versioned) · lengths · model roster · human-query strategy
corpus/<name>/                  # sources.jsonl · notes/queries/recall (claude+local) · hard_negatives.jsonl
results/<name>/                 # every analysis .json/.md, namespaced
scripts/engine.py               # orchestrator:  python scripts/engine.py <dataset> <phase>
```

**Phases** (each idempotent/resumable): `source → generate → mine → analyze → report`.
- **generate** — Claude authors via **Workflow** (remote, zero VRAM); local authors via the **safe Ollama driver** (`ollama ps == 0` gate → load → generate → stop → verify, one model resident, ever). Prompts come from `config.json` so each dataset's exact wording is stored and diffable.
- **analyze** — runs M1–M11 against `corpus/<name>/`, writes to `results/<name>/`; the existing scripts are parameterized by a `--dataset` root instead of the hard-coded `PUB`.
- **report** — assembles `results/<name>/` + a **cross-dataset** table vs `#0`.
- **Separation & reproducibility** — every artifact namespaced by `<name>`; `#0 (msmarco)` retrofitted into the same layout so nothing is special-cased; config + committed corpus are the anchor (results reproduce from data, not re-generation).

**Refactor cost:** the analysis scripts share one loader block and hard-code `PUB`; the port is mechanical (parameterize the root, keep the math byte-identical) and must be verified to reproduce dataset #0's current numbers exactly before any new dataset is trusted.

---

## Part 5 — Dataset plan

**#0 baseline** — `msmarco` (paraphrase), retrofitted, numbers frozen for comparison.

**Requirement (Emil, 2026-07-08):** the source must carry a **real, attached query — no
inferred/synthesized queries.** This points to **query-focused summarization (QFS)** datasets,
which ship *(query · source document · human summary)* triples. This **closes the human-query
gap of Part 3.3**: the attached query *is* the human query (M3/M4) and the reference summary
*is* the human note — both real, both free.

**Candidates (recorded for the full arc — do one, evaluate, then decide on the rest):**

| dataset | source | query | structure | availability / fit |
|---------|--------|-------|-----------|--------------------|
| **QMSum** `pszemraj/qmsum-cleaned` | meeting transcript (~4.7k words) | real, specific ("How did the PM introduce the prototype?") | query + transcript in `input`, human summary (~93w) in `output`; self-contained | **#1 — available, real query, ~50× compression, factual meeting content, on-theme with the memory scenario** |
| **SQuALITY** `pszemraj/SQuALITY-v1.3` | short story (~6.3k words) | real but **generic** ("What is the plot?") | single-doc, **4 human ref summaries** each; fiction | available, but generic queries hurt retrieval distinctiveness; fiction not facts |
| ~~WikiHowQA~~ | how-to article | real how-to query | — | **UNAVAILABLE** — only `wanicca/WikiHowQA-mnbvc` (Chinese) on the hub |
| AQuaMuSe | ~6 Common-Crawl docs | real NQ query | **multi-document** → messier | backup only |
| ~~LMGQS~~ | — | **machine-generated** query | excluded — query is inferred | ✗ |

**Order:** start with **#1 QMSum** (WikiHowQA's factual angle was preferred but it isn't on the hub;
QMSum keeps a real specific query + long source + free human note, and meeting summaries are
factual memory content). Query is the first line of `input`; the transcript follows — split on the
first newline. Run the full pipeline, compare to #0; then decide whether SQuALITY adds signal.

**Remaining decision:** include Claude authors in #1 now (subscription cost, session-limited) or
start **local-first** (Qwen/Llama/Gemma + size ladder — the harness-free clean signal) and add
Claude on reset. Recommend local-first.

Sources: LMGQS arXiv:2305.13086 · QMSum arXiv:2104.05938 (Yale-LILY/QMSum) · AQuaMuSe
arXiv:2010.12694 · WikiHowQA/SQuALITY surveyed in arXiv:2112.07637.

---

## Part 6 — The content-selection confound (critical; from adversarial review)

**The problem.** When notes are content-identical (paraphrase, #0), a self-pick in the
same-content competition (M5) can only come from *voice*. Under free summarization, models
**select different facts**; the recall query is written *from the model's own summary*, so it
inherits that selection. A self-pick can then come from **content overlap** (my query is about
the facts I kept; my note is the one that kept them), not language-shape. This fails in the
**worst direction**: content-selection is semantic, so it inflates the **e5** self-pick more
than BM25 → the residual goes **up** → a false "summarization amplifies shape." **The BM25
control does not neutralize it** — BM25 removes only the lexical half of content overlap; the
semantic half is exactly what widens the residual.

**Design response — the generate phase emits TWO arms per author:**
1. **`free`** — summarize the source in your own voice (realistic; carries selection).
2. **`ctrl`** — content-controlled: extract the source's key points **once** (neutral shared
   pass), then each author writes **those same points** up, at length, in its own voice.
   Content fixed, voice free — the study's core principle, restored, with real voice room
   (rewriting the 93-word reference would just recreate the #0 paraphrase problem, so the
   shared key-points must be **richer** than the reference summary).

**Reads:** `residual(free) − residual(ctrl)` = the content-selection contribution (a finding
in itself). `ctrl` is the clean shape measurement; `free` is the realistic one.

**Guard — content-divergence check (M12, new):** across authors' `free` summaries per source,
measure **entity / number / keyphrase overlap** (NOT raw e5 similarity — two summaries of one
source stay topic-close regardless of what they selected). Low divergence ⇒ selection is
constrained (QMSum's query-focus should help) ⇒ the `free` residual is trustworthy. This is the
exact analog of the §8.2 stylometry-homogeneity check.

**Key-point extractor:** one neutral pass per source producing a terse fact/entity/number list
(richer than the 93-word reference). Constant across authors, so the extractor's own voice does
not advantage any author. Default local (qwen2.5:14b, terse-facts prompt); upgradeable to Claude.

## Part 7 — Retrofit-reproduction guard

To *prove* #0 reproduces after the refactor, hold **byte-identical**: `np.argsort` **stable**
tie-breaking (`kind="stable"` where used; document argmax tie behavior), `BOOT_SEED`, e5
snapshot path, BM25 constants (k1=1.5, b=0.75), and the `passage:`/`query:` e5 prefixes. A
tie-break change would silently shift numbers and read as a refactor bug.

---

## Part 8 — Empirical dataset findings (test-first, 2026-07-08)

**Small-model summarization capability** (one real 2,418-word QMSum transcript, num_ctx=4096):
- `qwen2.5:0.5b` — **fails**: regurgitates the transcript verbatim, no compression.
- `gemma 2b` — **good**: faithful 56-word summary.
- `qwen2.5:3b` — rambly/over-includes, minor confusion.
- `qwen2.5:7b` — **good**: tight 53-word summary.
→ **Summarization floor ≈ 2B.** The size ladder's 0.5B rung can't summarize (a finding in
itself); the summarization roster should start ~2B.

**QMSum — rejected.** Only **162 distinct meetings** total; ≤3000w (safe num_ctx) = **14**,
≤5000w = 34. Reaching ~100 distinct sources needs 10–12k-word transcripts → num_ctx≈16k
(VRAM-crash territory) and lengths the small models can't handle. Not viable.

**Relaxation:** a 300–800w source already gives 6–10× compression (vs MS MARCO ~1×) — enough
voice room, and safe/handleable. We do NOT need 3000-word sources.

**#1 dataset → PubMedQA** (`qiaojin/PubMedQA`, `pqa_labeled`): real research **question** (query),
~271-word **abstract** (`context.contexts`, the source), 97-word **long_answer** (free human note),
1,000 expert-labeled examples, factual. Compression ~5× (modest but real). Fits all constraints:
real attached query, moderate source, human note+query, hundreds of distinct examples, 2B+ handle it.

---

## Part 9 — Final #1 dataset: AnswerSumm (register variety requirement)

**PubMedQA rejected (Emil):** all sources are formal medical abstracts → a **uniform formal
register** leaks into every summary and *compresses the voice variation we measure*. The source
register must be **varied/random**, not uniformly formal.

**#1 → AnswerSumm** (`alexfabbri/answersumm`): query-focused summarization over **28 StackExchange
communities** (ell, scifi, travel, music, bicycles, aviation, cooking, money, gaming, history,
buddhism, martialarts, gardening, politics, woodworking, …) → genuinely varied topics AND
registers. Real **query** = question title; **source** = the community answers (~723w median);
**human note** = the human summary (~84w). **~8× compression**, fits safe `num_ctx=2048`, 2B+ handle
it. Built via **stratified round-robin across forums** (5–6 each) → n=150, no single register
dominates. `scripts/engine.py source_answersumm`. QMSum corpus removed (non-viable, Part 8).
