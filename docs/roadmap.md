# Roadmap

The study is built as a chain of small experiments, each of which either earns the right to run the next one or kills the plan early. The two things most likely to sink the whole study — *can we hold content fixed across authors?* and *is the retrieval task even discriminating, or does everything hit at ceiling?* — are pulled to the very front, before we spend effort scaling anything.

Each phase lists its **goal**, the **small experiment** that carries it, the **deliverable**, and a **go/no-go gate**. A phase does not start until the previous gate is passed and written down. Gates can fail — a failed gate is information, and sometimes it's the result.

Legend: ☐ not started · ◐ in progress · ☑ done · ✖ failed/abandoned (with a note on why)

Paths below (`design/…`, `corpus/…`, `paper/…`) are written relative to the repo root.

---

## Phase 0 — Scaffolding & preregistration ◐
**Goal.** A clean public-repo skeleton and a design locked *before* any data exists, so we can't cherry-pick later.
**Small experiment.** None — setup only.
**Deliverable.** This repo: README, `docs/roadmap.md`, PAPER skeleton, `docs/concept.md`, `docs/brief.md`, `design/preregistration.md`, `design/hypotheses.md`, `design/metrics.md`, decision log. Model + embedder inventory confirmed on the tower.
**Gate.** Preregistration committed. Decided: Claude authors generated **on the subscription, no API key** (current tiers via subagent `model` override; specific/older versions via a session `/model` switch — and *possibly* a subagent version-pin, to be tested); local models via Ollama; **human writes the query row**; repo name = `EmilsLanguageShapeRetrieval` (`design/preregistration.md` §1, §Resolved). To settle in Phase 1: which versions `/model` offers on the plan, whether subagents accept a version override, and the held-out local judge — see §Open.

## Phase 1 — Content-fixed corpus feasibility ☐
**Goal.** Prove the pivot is achievable before betting the study on it: can different models rewrite the *same* neutral skeleton without smuggling in different content?
**Small experiment.** ~10–12 hand-authored skeletons × the **pilot slice** — Claude tiers `opus`/`sonnet`/`haiku` (subagents) + `llama3.2:3b` (Ollama) — each writing a note and a query per skeleton, **plus the human query row (Emil hand-writes them)**. Also **validate the generation plumbing**: confirm subagent generation + text-only extraction works, and **test whether a subagent accepts a specific version override** (if yes → parallel version fan-out later; if no → the `/model`-switch route). Settle the held-out local judge. Then a **content-fidelity check**: does each note/query still assert the skeleton's entities + relation + detail, and nothing extra that changes the fact? (Primary check is per-item fidelity *against the skeleton*, not pairwise "is A the same as B" — more defensible, see `design/metrics.md`.)
**Deliverable.** `corpus/pilot/` with provenance, plus a fidelity report (pass rate, examples of drift).
**Gate.** Fidelity pass rate high enough that the pivot holds (target ≥ 80%). If models systematically add/drop content, revise the skeleton format and generation prompts and re-run *before* scaling. If it can't be fixed, the study's foundation is unsound and we say so.

## Phase 2 — Diagonal smoke test & distractor calibration ☐
**Goal.** Find out, cheaply, whether there's any diagonal effect *and* whether the retrieval task actually discriminates. This is the single biggest risk to getting a signal at all.
**Small experiment.** Pilot corpus + a distractor pool, embedded with `e5-small`. Crucially, **include the human query row (and the cross-family local) in this smoke test, not later** — that is the *widest* shape contrast and the region where any effect is most detectable (`design/preregistration.md` §1 → "where the signal lives"). For each note-author's corpus, run same-author vs cross-author queries. Check three things: **(a)** the task is not at ceiling — if diagonal HIT@1 pins near 1.0 for everyone, distractors are too easy and no effect can show; **(b)** the instrument resolves the *wide* contrast (diagonal vs human/cross-family) — if even that is flat, e5-small can't see shape at this K and the fine version ladder is hopeless, which we'd rather learn now; **(c)** only then, whether adjacent Claude versions show anything. Tune distractor *hardness* (semantic adjacency to the facts) until the task lives off the ceiling.
**Deliverable.** A calibrated distractor pool spec + a first tiny diagonal-gap number (with the loud caveat that N and K are pilot-sized).
**Gate.** The task discriminates (diagonal not at ceiling) **and** either a measurable diagonal gap exists, or its absence is documented as an early honest finding. Do not scale until distractor hardness is settled.

## Phase 3 — Build the full content-fixed corpus ☐
**Goal.** The real dataset.
**Small experiment.** Scale to **K ≈ 500 vault-derived skeletons** (`design/preregistration.md` §3) × the full N-author roster (adds the Claude version ladder — one `/model` switch per older version — plus Qwen 4B/9B and Gemma; Fable is reserved as the judge, not an author). Blind generation (no model sees another's output), the §3 generation recipe (subscription generation, text-only capture), full provenance (`fact_id`, `author_model`, `kind`). Chunk per author/version with a checkpoint after each.
**Deliverable.** `corpus/` committed as a versioned artifact + a content-fidelity report with the **drop rate** (pairs discarded for drift) stated up front.
**Gate.** Corpus committed with provenance; drop rate reported, not hidden.

## Phase 4 — Retrieval matrix & the primary result (H1, the diagonal) ☐
**Goal.** The headline number.
**Small experiment.** Full N×N author matrix + a human query row, retrieved with `e5-small`. **Primary estimand: the diagonal-vs-off-diagonal HIT gap**, per rank {1,4,6,10}, computed at the fact level with bootstrap CIs resampled over *facts*. Spearman ρ(shape-distance, HIT) is reported but explicitly **secondary/exploratory** — with so few authors it has too few points to carry a headline.
**Deliverable.** The N×N heatmap, the diagonal-gap number with CI, MRR, and the human-anchor row.
**Gate.** Result reported with honest CIs whichever way it points. A null here (gap CI crosses zero) is a legitimate, publishable finding.

## Phase 5 — What is the shape made of? (decomposition / ablation) ☐
**Goal.** The "why" Emil actually cares about — not just *that* there's an effect but *what surface features carry it.*
**Small experiment.** A normalization ladder applied to both sides before retrieval: strip/normalize punctuation → normalize sentence length → lowercase/function-word flattening → full paraphrase-normalization. Measure how much of the diagonal advantage each step removes.
**Deliverable.** A decomposition chart: advantage remaining after each normalization. Whatever kills it names the shape.
**Gate.** None (exploratory). Reports what it finds, including "nothing we stripped mattered until full paraphrase," which would itself be informative.

## Phase 6 — Shape or same-facet? (the illusion test) ☐
**Goal.** Separate genuine surface-shape alignment from "the same mind re-picks the same angle."
**Small experiment.** Take a model's own query, have a *different* model rephrase it into that other model's shape while preserving the facet/angle. If the self-advantage survives the reshaping → it was facet/content selection. If it collapses → it was surface shape.
**Deliverable.** The survival/collapse result — the most direct real-vs-illusion answer in the terms Emil posed.
**Gate.** None (exploratory), but this is a first-class arm, not an afterthought.

## Phase 7 — Migration cost & robustness (H2 + robustness) ☐
**Goal.** The practical stakes, plus proof the effect isn't an artifact of one embedder or one shape axis.
**Small experiment.** Fix the query side (a held-out model, and the human row), vary the note-author, measure the retrieval drop of same-content notes vs the same-author baseline — the direct continuity/migration number. Then repeat the key Phase-4 results on a **second embedder** (`nomic-embed-text`) and a **second shape axis** (nomic-centroid distance) to check robustness. Cross-perplexity stays optional (Ollama logprob scoring of arbitrary text is unreliable).
**Deliverable.** Migration-drop (pp) + robustness replication across embedders/axes.
**Gate.** None; report robustness honestly, including where the effect fails to replicate.

## Phase 8 — Shape cards & paper finalize ☐
**Goal.** Let a reader *see* the shapes, and close the paper.
**Small experiment.** Build a shape card per model: function-word fingerprint, sentence-length distribution, punctuation rates, hedging tics, structural habits, with real note/query examples side by side.
**Deliverable.** `results/shape-cards/` + finalized `paper/PAPER.md`: H1/H2 verdicts (and the decomposition + illusion findings), the heatmap, the migration number, robustness, an honest limitations section, related work positioned against `docs/brief.md` §7.
**Gate.** Paper states verdicts with CIs and limitations; null results reported as plainly as positive ones.

---

## Notes on sequencing

- **De-risk before scale.** Phases 1–2 are deliberately tiny and can both fail fast. Most of the cost (Phases 3–4) only happens after the pivot and the task discrimination are proven.
- **The diagonal is the spine.** Phases 4–6 all interrogate the same object (the self-retrieval advantage): measure it, decompose it, then try to explain it away. If Phase 4 shows no diagonal, Phases 5–6 change from "explain the effect" to "confirm the null and understand why the pilot suggested otherwise."
- **Small things to settle in Phase 1** (nothing blocks scaffolding): which Claude versions `/model` offers on the plan, and the skeleton language (English vs franglais). See `design/preregistration.md` §Open. The big calls — subscription generation, the pilot slice, the two human query variants, K≈500 from the vault, Fable-as-judge, the repo name — are decided; see the decision log. (Settled by test: subagents can't be version-pinned — tier aliases only.)
