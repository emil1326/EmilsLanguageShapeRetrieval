# Preregistration

Locked *before* any data is generated, so choices can't be reverse-engineered from results. Changes after data exists must be logged in [`../docs/decisions/`](../docs/decisions/) with a reason and a date, and flagged in the paper. One decision is still **Open** (bottom) and belongs to Emil.

Status: **draft, pre-data.** Finalize the Open decision, then tag this file's commit as the frozen prereg.

## 1. Models — authors (N)

Decision (2026-07-02): the Claude authors are generated **on Emil's Claude subscription — no metered API key**. Two access modes:

- **Tiers (parallel):** spawn a subagent with a `model` override — `opus` (Opus 4.8), `sonnet` (Sonnet 5), `haiku` (Haiku 4.5). Fan out in one Workflow.
- **Specific versions incl. older (the migration ladder):** Emil switches the *session* model with `/model claude-opus-4-7` (etc.); the batch is then generated **directly as the switched-in main model**. **Sequential: one version per `/model` switch.** Availability of a given version = whatever Emil's `/model` picker offers (confirm the set in Phase 1).

> **Tested 2026-07-02 (settled):** the subagent `model` parameter accepts **only** the tier aliases `sonnet`/`opus`/`haiku`/`fable` — a version string like `claude-opus-4-7` is rejected with a hard `InputValidationError`. So **subagents cannot be version-pinned**; the version ladder is reachable only via the session `/model` switch (generated in the main loop, not a subagent).

**Claude authors.**

| Author | Access | Notes |
|--------|--------|-------|
| Opus 4.8 | tier `opus` / session | current base |
| Opus 4.7 / 4.6 / 4.5 | session `/model` switch | the version ladder |
| Sonnet 5 | tier `sonnet` / session | mid tier |
| Sonnet 4.6 | session `/model` switch | version step → Sonnet 5 |
| Haiku 4.5 | tier `haiku` | small tier |

**Fable 5 is reserved as the fidelity judge (§7), not used as an author** — the judge is a strong Claude model deliberately held out of the author set (per Emil: use Claude, not small local models, for anything requiring judgment).

**Local cross-family contrast (via Ollama).** The far-shape points — a null within Claude but a signal here (or vice-versa) is itself informative.

| Author | Family | Size |
|--------|--------|------|
| `qwen3.5:4b` | Qwen | 4B (small end of a size pair) |
| `qwen3.5:9b` | Qwen | 9B (large end) |
| `llama3.2:3b` | Llama | 3B |
| `gemma4:e2b` | Gemma | ~2B eff. |

Within-family axes available: **version** (Claude, via session-switch), **tier/size** (Claude tiers; Qwen 4B/9B), **family** (Claude vs local). **Not** available: training-seed siblings (nobody ships them) — dropped, stated plainly rather than faked.

**Notes are AI-authored only (load-bearing).** A note is the *agent's own memory*, written in the AI's words — **a user does not write an agent's memories, the agent does.** So the **human is a query-author only** (the recaller), never a note-author. The matrix is: **note-authors = the models** (× `condition`); **query-authors = the models + the human**. In the `custom-lang` condition the AI still authors the note — the user's `CLAUDE.md` only imposes a surface *style* on the AI's writing; the user supplies a style rule, not the memory. This asymmetry mirrors the real system: the agent writes memory, both the agent and the user recall it.

**Cost / operating limits.** Marginal cost is ~$0 (subscription), but generation runs on Emil's plan, so: **small batches, save incrementally to `corpus/`, don't fan out huge** (Emil's instruction). A pilot of ~12 skeletons × 4 authors × (note+query) ≈ ~96 generations is fine; the full run is chunked **per author/version, with a checkpoint after each** — and each older Claude version is one `/model` switch (Emil's action), so those batches are naturally sequential.

**Query design (decided 2026-07-02).** Each *model* query-author writes one natural recall query per fact. The *human* row is **two variants per fact**, because they are two genuinely different ways a person hits a memory:
  - **(a) recall query** — terse, search-style, how you'd type into a search box (real queries are documented to be terser than synthetic ones; brief §7.1).
  - **(b) prompt-as-query** — a **short** natural request fed *directly* as the retrieval query, how you'd actually type it (a symptom or quick question, often just a few words — e.g. `whats up with inference? kinda slow rn` — **not** a restatement of the fact). Real prompts are terse; leads that re-say the answer are unrealistic and were rejected.
  Workflow: **Claude drafts a "lead" for each; Emil reformulates into his own real voice** (franglais welcome — part of his shape). Stored as `human-recall` / `human-prompt` rows. Gives a free terse-vs-verbose query axis.
- **`recaller` tag per fact (from Emil, 2026-07-02):** who *naturally* queries a note. `human` (asked off a symptom/need), `agent` (the assistant surfaces it mid-task — habit/identity/philosophy facts, which a person never queries about themselves), or `both`. **The human query row only covers `human`/`both` facts** — for `agent`-only facts the realistic query-author *is* a model, and forcing a human query is fake. This is itself a finding about who-queries-what, and it becomes an analysis covariate (does the shape effect differ for human-askable vs agent-recalled facts?). At the 500-fact scale the human row is a **sample of human-askable facts** (~50–100), not all 500 — the tag makes that selection principled and keeps Emil's labor sane.

**Phase 1 pilot slice (decided 2026-07-02).** note-authors = `opus`, `sonnet`, `haiku`, `llama3.2:3b`; query-authors = those four **plus the two human rows** (Emil rewrites the ~12 leads for each variant). Deliberately uses the **always-available tiers** (no `/model` switching needed), so the pilot runs in one low-coordination pass. It spans big/mid/small Claude, a cross-family local, and the human — the widest contrasts, which is where signal is most detectable (see "where the signal lives" below). The **version ladder** (Opus 4.5/4.6/4.7, Sonnet 4.6 — each via a `/model` switch) and the other locals (Qwen 4B/9B, Gemma) enter the full run only after Phases 1–2 pass.

**Where the signal lives (expectation, stated before data).** e5-small is a tiny (~118M) paraphrase-invariant model, so the residual shape effect is small to begin with, and it should be **largest at the widest shape gap** (human vs model, cross-family) and **smallest between adjacent Claude versions** (Opus 4.5 vs 4.8) — the migration axis is the real-world-relevant scenario but likely the *lowest-signal* region. The preliminary numbers agree: human→Opus dropped ~0.45 at top-1 while Sonnet→Opus dropped only ~0.07. So the diagonal-vs-widest-contrast gap is the detectable headline; a flat version ladder is a legitimate (and interpretable) result *only if* the pilot first shows the instrument resolves the wide contrast. Design the pilot to prove detectability before betting on version gradients.

## 2. Retriever (fixed)

- **Primary:** `intfloat/multilingual-e5-small` via `sentence-transformers`, with the mandatory `query:` / `passage:` prefixes. This is the memory system's actual embedder.
- **Robustness (Phase 7):** `nomic-embed-text` via Ollama.
- The retriever is **never** an LLM and never changes within a cell. Swapping it is explicitly *not* what this study varies (that is the embedder-migration problem, which re-embedding solves; ours does not).

## 3. Corpus

- **K ≈ 500 fact skeletons.** Neutral, style-free — `fact_id`, `cluster`, `fact` (entities + relation), `detail`, `recaller` (`human`/`agent`/`both` — see § Query design). **Derived from the sibling repo's real vault** (`EmilsRecallIndexModelTest/corpus/vault/`, ~687 notes across Emil's real clusters: `rocm-gpu`, `work-habits`, `unity-tooling`, `feature-checker`, `performance`, `identity-values`, `side-projects`, …) by stripping each note's franglais first-person phrasing down to a neutral skeleton. This is exactly the brief's "draw from real note content, strip the phrasing," and it gives domain-authentic content at scale (~500 after dropping notes too thin/duplicative to strip cleanly). Skeletons are written in neutral English; each author then adds its own shape (models mostly English; the human row may be franglais — that language choice is a *real* part of the human's shape, not a confound to remove). Committed as a versioned artifact. The pilot uses ~12 vault-derived skeletons (`corpus/pilot/skeletons.jsonl`, drafted).
- **Distractor pool:** a fixed set of unrelated notes, held constant across every cell. **Hardness calibrated in Phase 2** so the diagonal is not at ceiling — semantic adjacency tuned until the task genuinely discriminates. Size and construction locked after Phase 2 and recorded here.
- **Blind generation:** no model sees another model's output. Full provenance per item: `fact_id`, `author` (tier alias, e.g. `opus`), **`model_id`** (the *resolved* version, e.g. `claude-opus-4-8` — captured from the run transcripts, since the aliases drift over time), `condition` (`default`/`custom-lang`), `kind` (note|query). The full run captures `model_id` per batch the same way.
- **Generation mechanism (subscription, two modes — see §1).** Current tiers via **subagents** with a `model` override (`opus`/`sonnet`/`haiku`/`fable`), fanned out in a Workflow; specific/older versions via a **session `/model` switch** (Emil's action) with the batch generated as the switched-in version. Local authors via **Ollama**. Small batches, incremental saves to `corpus/` after each author/version.
- **Generation recipe (we want each model's *typical* natural shape, not its reasoning):**
  - **Capture only the answer text.** Each author gets a minimal "rewrite this fact as a note (title+summary+body) / as a recall query, in your natural style" prompt, and we **extract only the returned prose** into the corpus — never any reasoning/thinking. Determinism isn't the reproducibility mechanism here (subagents and Ollama aren't bit-deterministic); the **committed corpus is**.
  - **User style guide = a first-class author CONDITION (2026-07-02, Emil's reframe).** Claude subagents inherit the user's global `~/.claude/CLAUDE.md`. When that file carries a **writing-style guide** (Emil's does — franglais, `xD`, `wayyyy`, no em-dashes…), it steers *every* Claude author toward one imposed voice (a diagnostic subagent quoted it verbatim; the first batch emitted `xD`×3 / `wayyyy`×1 across tiers). Instead of only killing this as a confound, we make it an explicit **condition** — a real user's `CLAUDE.md` style rules are common, so "how a model authors when steered by a user's custom language instructions" is a realistic thing to measure. **Two conditions per Claude author, same isolated workflow, only the style guide differs:**
    - `default` — no user style guide (the model's native voice). Requires the **clean-room**: `.claude/settings.json` sets `claudeMdExcludes: ["~/.claude/CLAUDE.md", "**/.claude/CLAUDE.md"]`. It only loads in a session started *after* the setting exists (settings + `CLAUDE.md` are cached at startup — mid-session edits/moves do **not** work; confirmed by test). Protocol: fresh session → **verify a diagnostic subagent reports no writing-style guidance** → then generate. Files: `notes.jsonl` / `model_queries.jsonl` (`condition: default`). Verified clean: 0 style tokens.
    - `custom-lang` — a user's `CLAUDE.md` style guide present (a normal session). Verify the guide *is* loaded. Files: `notes.custom-lang.jsonl` / `model_queries.custom-lang.jsonl` (`condition: custom-lang`).
    Every note/query row carries a `condition` field. **Sub-hypothesis (exploratory, on-thesis):** custom-lang instructions (a) *homogenize* the Claude authors toward the user's voice (shrinking within-Claude shape spread), and (b) *improve* retrieval of the **human's own** queries — because the notes now sit in the human's style — making a user's `CLAUDE.md` an unintended **retrieval-alignment mechanism**. Novel and practical.
  - **Residual confound — the base harness.** In the `default` condition (style guide excluded), subagents still run under the base Claude Code agent system prompt, which may nudge style — but it is *constant across all Claude tiers*, so within-Claude comparisons hold. Local (Ollama) authors and the human writer never pass through this harness and are unaffected. Keep generation prompts minimal and identical across tiers; report the residual in limitations.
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
- **Judge:** a strong Claude model — **Fable 5, reserved and never used as an author** (per Emil: judgment tasks use Claude, not small local models). Fable rates every generated note/query for fidelity to its skeleton. Because Fable is the same *family* as the Claude authors, two mitigations close the self-preference gap the guard-rail warns about:
  - **Blinding.** The judge sees only `{skeleton, candidate text}` and answers a factual-entailment question (does the text assert the skeleton's entities + relation + detail, adding nothing that changes the fact?) — it **never sees the author's identity**, so it cannot preferentially pass its own family.
  - **It's an entailment check, not a quality/preference judgment.** Self-preference operates by equating quality with own-token-likelihood; a yes/no fidelity check barely exposes that pathway.
  - **Validated.** Emil (or a spot-check) reviews a sample of Fable's pass/drop calls to confirm it is calling fidelity correctly. The residual limitation (a model may still *implicitly* recognize its own family's style) is reported.
  - Perfect non-family independence isn't reachable subscription-only (no GPT/Gemini), so a blinded, reserved, validated Fable is the strongest defensible judge within the constraints. The **drop rate is reported per author** so the check's strictness stays visible.
- **Drop rule:** items failing fidelity are dropped; the **drop rate is reported** in the paper, per author.

## 8. Metrics tracked (do not collapse to one)

Per (A,B) cell: HIT@{1,4,6,10}, MRR. Aggregate: diagonal gap (primary), N×N heatmap, ρ (secondary), H2 migration drop (pp), decomposition ladder deltas, shape-vs-facet survival. Full definitions in [`metrics.md`](metrics.md).

## 9. What counts as a null (declared before seeing data)

The effect is **null** if the diagonal-gap CI crosses zero at every rank. That is a legitimate, reportable finding — it would mean the original observation was a small-sample, single-family artifact. We commit to reporting it as plainly as a positive result.

---

## Resolved (2026-07-02, Emil)

- **Claude as author — YES**, generated **on the subscription, not an API key** (§1). Tiers via subagent `model` override; older versions via a session `/model` switch. **Tested & settled:** subagents can't be version-pinned (tier aliases only) — versions run in the main loop after a `/model` switch.
- **K ≈ 500 facts, derived from the sibling vault** (`EmilsRecallIndexModelTest/corpus/vault/`) by stripping real notes to neutral skeletons (§3). Replaces the earlier 60–120 and the study-meta placeholder facts. `cluster` field matches the sibling's convention.
- **Fidelity judge = Fable 5, reserved (not an author), blinded, entailment-framed, spot-checked** (§7) — per Emil, judgment tasks use a strong Claude model, not a small local one.
- **Query design:** models write one recall query each; the **human writes two variants** (terse recall + full prompt-as-query) that Emil reformulates from Claude-drafted leads into his real voice (§ Query design).
- **Phase 1 pilot** (§1): note-authors `opus`, `sonnet`, `haiku`, `llama3.2:3b` + the two human rows. Expand (version ladder, Qwen, Gemma) after Phases 1–2 pass.
- **GitHub: local commits only** — Emil pushes when ready; do not push. Stay ready.
- **Public repo name = `EmilsLanguageShapeRetrieval`** (folder rename applied).

## Open (small, settle in Phase 1 — nothing blocks scaffolding)

1. **Skeleton language** — neutral English (current default) vs franglais-neutral to match the real domain register. Flagged; leaning English for a clean content/language hold.
2. **Distractor pool source + hardness** — calibrated empirically in Phase 2 (candidate: unused vault notes as semantically-adjacent distractors).
