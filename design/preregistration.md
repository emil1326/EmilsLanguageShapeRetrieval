# Preregistration

Locked *before* any data is generated, so choices can't be reverse-engineered from results. Changes after data exists must be logged in [`../docs/decisions/`](../docs/decisions/) with a reason and a date, and flagged in the paper. One decision is still **Open** (bottom) and belongs to Emil.

Status: **draft, pre-data.** Finalize the Open decision, then tag this file's commit as the frozen prereg.

## 1. Models — authors (N)

Decision (2026-07-02): the Claude authors are generated **on Emil's Claude subscription — no metered API key**. Two access modes, both subscription:

- **Tiers (parallel, no coordination):** spawn a subagent with a `model` override — `opus` (Opus 4.8), `sonnet` (Sonnet 5), `haiku` (Haiku 4.5), `fable` (Fable 5). Fan these out in one Workflow.
- **Specific versions incl. older (the migration ladder):** Emil switches the *session* model with `/model claude-opus-4-7` (etc.); the main loop — and any inherit-model subagents — then run as that version, and generate that version's batch. **Sequential: one version per `/model` switch**, which fits the "small batches, save as you go" constraint. This is how the Opus 4.5→4.6→4.7→4.8 ladder and Sonnet 4.6→5 get authored.

So the version ladder **is** available (I wrongly removed it once) — it just costs a manual `/model` switch per version-batch instead of a per-subagent override. Availability of any given version = whatever Emil's `/model` picker offers on his plan (confirm the set in Phase 1).

**Claude authors.**

| Author | Access | Notes |
|--------|--------|-------|
| Opus 4.8 | tier `opus`, or session | current base — the "new query" end of migration |
| Opus 4.7 / 4.6 / 4.5 | session `/model` switch | the version ladder (older = "old notes" end) |
| Sonnet 5 | tier `sonnet`, or session | mid tier |
| Sonnet 4.6 | session `/model` switch | version step → Sonnet 5 |
| Haiku 4.5 | tier `haiku` | small tier |
| Fable 5 | tier `fable` | most-capable tier |

**Local cross-family contrast (via Ollama).** The far-shape points — a null within Claude but a signal here (or vice-versa) is itself informative.

| Author | Family | Size |
|--------|--------|------|
| `qwen3.5:4b` | Qwen | 4B (small end of a size pair) |
| `qwen3.5:9b` | Qwen | 9B (large end) |
| `llama3.2:3b` | Llama | 3B |
| `gemma4:e2b` | Gemma | ~2B eff. |

Within-family axes available: **version** (Claude, via session-switch), **tier/size** (Claude tiers; Qwen 4B/9B), **family** (Claude vs local). **Not** available: training-seed siblings (nobody ships them) — dropped, stated plainly rather than faked.

**Cost / operating limits.** Marginal cost is ~$0 (subscription), but generation runs on Emil's plan, so: **small batches, save incrementally to `corpus/`, don't fan out huge** (Emil's instruction). A pilot of ~12 skeletons × 4 authors × (note+query) ≈ ~96 generations is fine; the full run is chunked **per author/version, with a checkpoint after each** — and each older Claude version is one `/model` switch (Emil's action), so those batches are naturally sequential.

**Phase 1 pilot slice (decided 2026-07-02).** note-authors = `opus`, `sonnet`, `haiku`, `llama3.2:3b`; query-authors = those four **plus a human row** (Emil hand-writes the ~10–12 recall queries). Deliberately uses the **always-available tiers** (no `/model` switching needed), so the pilot runs in one low-coordination pass. It spans big/mid/small Claude, a cross-family local, and the human — the widest contrasts, which is where signal is most detectable (see "where the signal lives" below). The **version ladder** (Opus 4.5/4.6/4.7, Sonnet 4.6 — each via a `/model` switch) and the other locals (Qwen 4B/9B, Gemma, Fable) enter the full run only after Phases 1–2 pass. We may test one version-switch batch in the pilot just to confirm the mechanism.

**Where the signal lives (expectation, stated before data).** e5-small is a tiny (~118M) paraphrase-invariant model, so the residual shape effect is small to begin with, and it should be **largest at the widest shape gap** (human vs model, cross-family) and **smallest between adjacent Claude versions** (Opus 4.5 vs 4.8) — the migration axis is the real-world-relevant scenario but likely the *lowest-signal* region. The preliminary numbers agree: human→Opus dropped ~0.45 at top-1 while Sonnet→Opus dropped only ~0.07. So the diagonal-vs-widest-contrast gap is the detectable headline; a flat version ladder is a legitimate (and interpretable) result *only if* the pilot first shows the instrument resolves the wide contrast. Design the pilot to prove detectability before betting on version gradients.

## 2. Retriever (fixed)

- **Primary:** `intfloat/multilingual-e5-small` via `sentence-transformers`, with the mandatory `query:` / `passage:` prefixes. This is the memory system's actual embedder.
- **Robustness (Phase 7):** `nomic-embed-text` via Ollama.
- The retriever is **never** an LLM and never changes within a cell. Swapping it is explicitly *not* what this study varies (that is the embedder-migration problem, which re-embedding solves; ours does not).

## 3. Corpus

- **K ≈ 60–120 fact skeletons.** Neutral, style-free (entities + relation + detail). Hand-authored and/or drawn from real note *content* with the phrasing stripped. Committed as a versioned artifact.
- **Distractor pool:** a fixed set of unrelated notes, held constant across every cell. **Hardness calibrated in Phase 2** so the diagonal is not at ceiling — semantic adjacency tuned until the task genuinely discriminates. Size and construction locked after Phase 2 and recorded here.
- **Blind generation:** no model sees another model's output. Full provenance per item: `fact_id`, `author_model`, `kind` (note|query), generation params.
- **Generation mechanism (subscription, two modes — see §1).** Current tiers via **subagents** with a `model` override (`opus`/`sonnet`/`haiku`/`fable`), fanned out in a Workflow; specific/older versions via a **session `/model` switch** (Emil's action) with the batch generated as the switched-in version. Local authors via **Ollama**. Small batches, incremental saves to `corpus/` after each author/version.
- **Generation recipe (we want each model's *typical* natural shape, not its reasoning):**
  - **Capture only the answer text.** Each author gets a minimal "rewrite this fact as a note (title+summary+body) / as a recall query, in your natural style" prompt, and we **extract only the returned prose** into the corpus — never any reasoning/thinking. Determinism isn't the reproducibility mechanism here (subagents and Ollama aren't bit-deterministic); the **committed corpus is**.
  - **Known confound — the subagent harness.** Claude subagents run under the Claude Code agent system prompt, which may nudge style. It is *shared across all Claude authors* (so within-Claude comparisons stay clean) but differs from the locals' framing; the human writes freely. Logged and reported in limitations. Keep the generation prompt minimal and identical across Claude tiers to hold the harness constant.
  - Log the effective setup per author (mechanism, prompt version) with each item.

## 4. Primary estimand (the headline)

**The diagonal gap:** for each rank k ∈ {1,4,6,10}, the difference between same-author HIT@k and cross-author HIT@k on the *same fact*, aggregated over facts, with a **paired bootstrap CI resampled over facts**. MRR reported alongside. Expected largest at k=1 if the effect is real.

## 5. Secondary / exploratory (declared as such up front)

- **Spearman ρ(shape-distance, HIT@k)** across author pairs — reported, but **secondary/exploratory**: even the full roster is too few independent points to headline a pair-wise correlation. It does not get promoted to primary regardless of how it comes out.
- The full **N×N heatmap** (+ human row) — descriptive.
- **H2 migration drop** (Phase 7), **decomposition ladder** (Phase 5), **shape-vs-facet** test (Phase 6) — first-class arms, but downstream of establishing the diagonal.

## 6. Shape-distance axes (independent of the retriever)

- **Primary:** stylometry — function-word distribution, sentence-length distribution, punctuation rates, type-token ratio → model×model distance matrix. Chosen a priori as primary because it is cheap and *genuinely independent* of `e5`.
- **Secondary:** centroid distance under `nomic-embed-text` (a different embedder than the retriever).
- **Optional:** cross-perplexity — only if Ollama gives reliable logprobs for scoring arbitrary text; it is not allowed to block anything.

If axes disagree on the model ordering, the **primary (stylometry)** axis is the one tied to the preregistered conclusion; the others are robustness context. No post-hoc axis switching.

## 7. Content-fidelity check (guarding the pivot)

- **Primary check:** per-item fidelity *against the skeleton* — does this note/query still assert the skeleton's entities + relation + detail, adding nothing that changes the fact? (More defensible than pairwise "is A equivalent to B", and it sidesteps part of the judge-family collision.)
- **Judge:** a model that is **not** among the author models. With no external API (subscription-only) and the Claude tiers + several locals all serving as authors, the judge is a **held-out local model** pulled specifically for judging and never used as an author (e.g. a Mistral or Phi via Ollama). Fixed for the whole study and named in Phase 1. A held-out local is a weaker judge than a frontier model, but the fidelity task (does this text assert the skeleton's entities + relation + detail?) is simple enough for a mid local model; the drop rate is reported so the check's strictness is visible. (Using a Claude tier as judge is disallowed — it would be judging its own family's authors.)
- **Drop rule:** items failing fidelity are dropped; the **drop rate is reported** in the paper, per author.

## 8. Metrics tracked (do not collapse to one)

Per (A,B) cell: HIT@{1,4,6,10}, MRR. Aggregate: diagonal gap (primary), N×N heatmap, ρ (secondary), H2 migration drop (pp), decomposition ladder deltas, shape-vs-facet survival. Full definitions in [`metrics.md`](metrics.md).

## 9. What counts as a null (declared before seeing data)

The effect is **null** if the diagonal-gap CI crosses zero at every rank. That is a legitimate, reportable finding — it would mean the original observation was a small-sample, single-family artifact. We commit to reporting it as plainly as a positive result.

---

## Resolved (2026-07-02, Emil)

- **Claude as author — YES**, generated **on the subscription, not an API key** (§1). Two access modes: current tiers via subagent `model` override; specific/older versions via a session `/model` switch. So the within-Claude axes are **both** version (Opus 4.5→4.8, via session-switch) **and** tier/size — the migration ladder stays in scope.
- **Fidelity judge = a held-out local model** (§7) — no external API, so a Mistral/Phi-class Ollama model pulled just for judging; exact model picked in Phase 1.
- **Phase 1 pilot** (§1): note-authors `opus`, `sonnet`, `haiku`, `llama3.2:3b` + the human query row. Expand (add `fable`, Qwen, Gemma) only after Phases 1–2 pass.
- **Human query row = Emil hand-writes the ~10–12 pilot recall queries.** A genuinely different-shape source, the honest ceiling — not model-drafted. Real labor; gates the pilot's most informative row.
- **Public repo name = `EmilsLanguageShapeRetrieval`** (folder rename applied).

## Open (small, settle in Phase 1 — nothing blocks scaffolding)

1. **Exact held-out judge model** (which Ollama model to pull for fidelity judging).
2. **Distractor pool source + hardness** — calibrated empirically in Phase 2.
