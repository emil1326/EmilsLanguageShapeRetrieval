# Preregistration

Locked *before* any data is generated, so choices can't be reverse-engineered from results. Changes after data exists must be logged in [`../docs/decisions/`](../docs/decisions/) with a reason and a date, and flagged in the paper. One decision is still **Open** (bottom) and belongs to Emil.

Status: **draft, pre-data.** Finalize the Open decision, then tag this file's commit as the frozen prereg.

## 1. Models — authors (N)

Decision (2026-07-02): **use the Claude version stack as the primary author set** — it is the model family the original observation is about, and a within-family version ladder is the cleanest possible migration axis (H2). Local models stay as a cross-family / far-shape contrast. The human is the far anchor.

**Claude version ladder (primary — the migration axis).** Via the Anthropic API. All at $5/$25 per 1M except where noted. Pin the exact IDs; verify callability in Phase 1 before scaling.

| Author | Model ID | Role |
|--------|----------|------|
| Opus 4.8 | `claude-opus-4-8` | current base model — the "new query" end of migration |
| Opus 4.7 | `claude-opus-4-7` | version step |
| Opus 4.6 | `claude-opus-4-6` | version step |
| Opus 4.5 | `claude-opus-4-5` | reliable "old notes" end of the ladder |
| Opus 4.1 | `claude-opus-4-1` | optional older point — **retires 2026-08-05**, use while it lasts |
| Opus 4.0 | `claude-opus-4-0` | ⚠️ was slated to retire 2026-06-15 — **verify in Phase 1**; if 404, drop it and use 4.1/4.5 as the old end |
| Sonnet 4.6 | `claude-sonnet-4-6` | second within-family version step (→ Sonnet 5); $3/$15 |
| Sonnet 5 | `claude-sonnet-5` | cross-tier + version successor to 4.6; $3/$15 |
| Haiku 4.5 | `claude-haiku-4-5` | small Claude, different tier; $1/$5 |

**Local cross-family contrast (via Ollama).** The far-shape points — a null on the Claude ladder but a signal here (or vice-versa) is itself informative.

| Author | Family | Size |
|--------|--------|------|
| `qwen3.5:4b` | Qwen | 4B (small end of a size pair) |
| `qwen3.5:9b` | Qwen | 9B (large end) |
| `llama3.2:3b` | Llama | 3B |
| `gemma4:e2b` | Gemma | ~2B eff. |

We have a within-family **size** pair (Qwen 4B/9B) and now a within-family **version** ladder (the Opus line) — but **no training-seed variants** (nobody ships seed-siblings of these), so the seed-level shape axis from the brief is **not testable here** and is dropped. Stated plainly rather than faked.

**Cost.** Claude-authored corpus ≈ $10–20 for K≈100 (note+query per fact per model); full study with the decomposition/reshape arms well under $50. Retrieval and stylometry are local and free. Needs an Anthropic API key (Open decision below is only about scope, not whether).

**MVP slice.** Don't generate the full ~13-author matrix in Phase 1. The de-risking pilot uses a small slice that spans the *widest* shape contrasts, because that is where any signal is most detectable (see "where the signal lives" below): note-authors = one current Opus (`claude-opus-4-8`), one distant Opus (`claude-opus-4-5`), one local (`llama3.2:3b`); query-authors = those three **plus a human row** (Emil's hand-written queries). Scale to the full roster and the fine version gradient only after Phases 1–2 show the task can detect *anything*.

**Where the signal lives (expectation, stated before data).** e5-small is a tiny (~118M) paraphrase-invariant model, so the residual shape effect is small to begin with, and it should be **largest at the widest shape gap** (human vs model, cross-family) and **smallest between adjacent Claude versions** (Opus 4.5 vs 4.8) — the migration axis is the real-world-relevant scenario but likely the *lowest-signal* region. The preliminary numbers agree: human→Opus dropped ~0.45 at top-1 while Sonnet→Opus dropped only ~0.07. So the diagonal-vs-widest-contrast gap is the detectable headline; a flat version ladder is a legitimate (and interpretable) result *only if* the pilot first shows the instrument resolves the wide contrast. Design the pilot to prove detectability before betting on version gradients.

## 2. Retriever (fixed)

- **Primary:** `intfloat/multilingual-e5-small` via `sentence-transformers`, with the mandatory `query:` / `passage:` prefixes. This is the memory system's actual embedder.
- **Robustness (Phase 7):** `nomic-embed-text` via Ollama.
- The retriever is **never** an LLM and never changes within a cell. Swapping it is explicitly *not* what this study varies (that is the embedder-migration problem, which re-embedding solves; ours does not).

## 3. Corpus

- **K ≈ 60–120 fact skeletons.** Neutral, style-free (entities + relation + detail). Hand-authored and/or drawn from real note *content* with the phrasing stripped. Committed as a versioned artifact.
- **Distractor pool:** a fixed set of unrelated notes, held constant across every cell. **Hardness calibrated in Phase 2** so the diagonal is not at ceiling — semantic adjacency tuned until the task genuinely discriminates. Size and construction locked after Phase 2 and recorded here.
- **Blind generation:** no model sees another model's output. Full provenance per item: `fact_id`, `author_model`, `kind` (note|query), generation params.
- **Generation recipe (uniform across the roster, executable everywhere):** we want each model's *typical* natural shape, not its reasoning and not sampling noise.
  - **No sampling params.** `temperature`/`top_p`/`top_k` are *rejected with a 400* on Opus 4.7/4.8 and Sonnet 5, so a "low temperature" knob is **not uniformly available** — do not rely on it. Omit sampling params entirely on all Claude authors; for the local (Ollama) authors, use a low fixed temperature. Determinism is not the reproducibility mechanism here anyway — the **committed corpus is** (neither the API nor Ollama is bit-deterministic).
  - **Thinking off, capture only the answer.** Newer Claude models run adaptive thinking, which would leak reasoning tokens into the note. Suppress thinking where the model allows it and **extract only the final `text` block(s)** into the corpus — never thinking content. Otherwise the reasoning trace contaminates the exact surface shape we are measuring.
  - Log the effective recipe per model (thinking mode, any params) with each item.

## 4. Primary estimand (the headline)

**The diagonal gap:** for each rank k ∈ {1,4,6,10}, the difference between same-author HIT@k and cross-author HIT@k on the *same fact*, aggregated over facts, with a **paired bootstrap CI resampled over facts**. MRR reported alongside. Expected largest at k=1 if the effect is real.

## 5. Secondary / exploratory (declared as such up front)

- **Spearman ρ(shape-distance, HIT@k)** across author pairs — reported, but **secondary/exploratory**: with 4–5 authors it has too few independent points to headline. It does not get promoted to primary regardless of how it comes out.
- The full **N×N heatmap** (+ human row) — descriptive.
- **H2 migration drop** (Phase 7), **decomposition ladder** (Phase 5), **shape-vs-facet** test (Phase 6) — first-class arms, but downstream of establishing the diagonal.

## 6. Shape-distance axes (independent of the retriever)

- **Primary:** stylometry — function-word distribution, sentence-length distribution, punctuation rates, type-token ratio → model×model distance matrix. Chosen a priori as primary because it is cheap and *genuinely independent* of `e5`.
- **Secondary:** centroid distance under `nomic-embed-text` (a different embedder than the retriever).
- **Optional:** cross-perplexity — only if Ollama gives reliable logprobs for scoring arbitrary text; it is not allowed to block anything.

If axes disagree on the model ordering, the **primary (stylometry)** axis is the one tied to the preregistered conclusion; the others are robustness context. No post-hoc axis switching.

## 7. Content-fidelity check (guarding the pivot)

- **Primary check:** per-item fidelity *against the skeleton* — does this note/query still assert the skeleton's entities + relation + detail, adding nothing that changes the fact? (More defensible than pairwise "is A equivalent to B", and it sidesteps part of the judge-family collision.)
- **Judge:** a model that is **not** among the author models. Because the authors now span the whole Claude stack **and** the local models, the judge must be outside both — a genuinely third-party model (GPT/Gemini via API, or a capable local model we deliberately hold out of the author roster, e.g. a Mistral/Phi we don't otherwise use). The exact judge is a sub-decision to settle in Phase 1; whatever we pick, it is fixed for the whole study and named here.
- **Drop rule:** items failing fidelity are dropped; the **drop rate is reported** in the paper, per author.

## 8. Metrics tracked (do not collapse to one)

Per (A,B) cell: HIT@{1,4,6,10}, MRR. Aggregate: diagonal gap (primary), N×N heatmap, ρ (secondary), H2 migration drop (pp), decomposition ladder deltas, shape-vs-facet survival. Full definitions in [`metrics.md`](metrics.md).

## 9. What counts as a null (declared before seeing data)

The effect is **null** if the diagonal-gap CI crosses zero at every rank. That is a legitimate, reportable finding — it would mean the original observation was a small-sample, single-family artifact. We commit to reporting it as plainly as a positive result.

---

## Resolved

- **Claude as author — YES (2026-07-02, Emil).** Use the Claude version stack as the primary author set (§1); local models as cross-family contrast. This makes the Opus version ladder the H2/migration axis. Consequence: the fidelity judge must be a genuinely third-party model (§7).

## Open decisions (Emil's to make)

1. **Anthropic API key + scope.** We need a key wired in (env var, kept out of git via `.gitignore`) before Phase 1 can call the Claude ladder. Scope question: run the **full ~9-model Claude roster**, or start with the **3-author MVP slice** (§1) and expand once Phases 1–2 pass? (Cost is ~$10–20 either way; the slice just de-risks faster.) *Blocks: Phase 1 generation.*
2. **Fidelity judge vendor.** Third-party model outside all authors — GPT/Gemini via API, or a held-out local model. *Can be settled in Phase 1; not blocking scaffolding.*
3. **Human query row (real labor, not a config flag).** The human row is the widest-shape contrast and the region where the effect is most detectable, so it moves *into the Phase 2 pilot*, not "if time". That needs **Emil to hand-write ~K realistic recall queries** for the skeletons (start with ~10–12 for the pilot). This is a scheduling dependency that could silently stall Phase 2 — flag it early. *Blocks: the pilot's most informative row.*
4. **Public repo name.** The working folder is `AiLangShapeInRetreival` — "Retreival" is misspelled. Cheap to rename now, annoying after the repo is public and cloned. *Blocks: nothing technical; only the final GitHub URL.*
