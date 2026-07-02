# Roadmap

The study is built as a chain of small experiments, each of which either earns the right to run the next one or kills the plan early. The two things most likely to sink the whole study — *can we hold content fixed across authors?* and *is the retrieval task even discriminating, or does everything hit at ceiling?* — are pulled to the very front, before we spend effort scaling anything.

Each phase lists its **goal**, the **small experiment** that carries it, the **deliverable**, and a **go/no-go gate**. A phase does not start until the previous gate is passed and written down. Gates can fail — a failed gate is information, and sometimes it's the result.

Legend: ☐ not started · ◐ in progress · ☑ done · ✖ failed/abandoned (with a note on why)

---

## Phase 0 — Scaffolding & preregistration ◐
**Goal.** A clean public-repo skeleton and a design locked *before* any data exists, so we can't cherry-pick later.
**Small experiment.** None — setup only.
**Deliverable.** This repo: README, ROADMAP, PAPER skeleton, `docs/concept.md`, `design/preregistration.md`, `design/hypotheses.md`, `design/metrics.md`, decision log. Model + embedder inventory confirmed on the tower.
**Gate.** Preregistration committed. Author set decided: **the Claude version stack is the primary author set** (Opus 4.5→4.8 ladder + Sonnet 4.6→5 + Haiku 4.5), local models as cross-family contrast (`design/preregistration.md` §1). Remaining before Phase 1: an Anthropic API key wired in, and the roster scope (full set vs 3-author MVP slice) — see `design/preregistration.md` §Open.

## Phase 1 — Content-fixed corpus feasibility ☐
**Goal.** Prove the pivot is achievable before betting the study on it: can different models rewrite the *same* neutral skeleton without smuggling in different content?
**Small experiment.** ~10–12 hand-authored skeletons × the **3-author MVP slice** spanning the key contrasts — one current Opus (`claude-opus-4-8`), one distant Opus (`claude-opus-4-5`), one local (`llama3.2:3b`). Each writes a note and a query per skeleton. Also **verify `claude-opus-4-0` callability** here (it may be retired) and settle the fidelity-judge vendor. Then a **content-fidelity check**: does each note/query still assert the skeleton's entities + relation + detail, and nothing extra that changes the fact? (Primary check is per-item fidelity *against the skeleton*, not pairwise "is A the same as B" — more defensible, see `design/metrics.md`.)
**Deliverable.** `corpus/pilot/` with provenance, plus a fidelity report (pass rate, examples of drift).
**Gate.** Fidelity pass rate high enough that the pivot holds (target ≥ 80%). If models systematically add/drop content, revise the skeleton format and generation prompts and re-run *before* scaling. If it can't be fixed, the study's foundation is unsound and we say so.

## Phase 2 — Diagonal smoke test & distractor calibration ☐
**Goal.** Find out, cheaply, whether there's any diagonal effect *and* whether the retrieval task actually discriminates. This is the single biggest risk to getting a signal at all.
**Small experiment.** Pilot corpus + a distractor pool, embedded with `e5-small`. Crucially, **include the human query row (and the cross-family local) in this smoke test, not later** — that is the *widest* shape contrast and the region where any effect is most detectable (`design/preregistration.md` §1 → "where the signal lives"). For each note-author's corpus, run same-author vs cross-author queries. Check three things: **(a)** the task is not at ceiling — if diagonal HIT@1 pins near 1.0 for everyone, distractors are too easy and no effect can show; **(b)** the instrument resolves the *wide* contrast (diagonal vs human/cross-family) — if even that is flat, e5-small can't see shape at this K and the fine version ladder is hopeless, which we'd rather learn now; **(c)** only then, whether adjacent Claude versions show anything. Tune distractor *hardness* (semantic adjacency to the facts) until the task lives off the ceiling.
**Deliverable.** A calibrated distractor pool spec + a first tiny diagonal-gap number (with the loud caveat that N and K are pilot-sized).
**Gate.** The task discriminates (diagonal not at ceiling) **and** either a measurable diagonal gap exists, or its absence is documented as an early honest finding. Do not scale until distractor hardness is settled.

## Phase 3 — Build the full content-fixed corpus ☐
**Goal.** The real dataset.
**Small experiment.** Scale to K ≈ 60–120 skeletons × N authors (locals + Claude if enabled). Blind generation (no model sees another's output), low temperature, full provenance (`fact_id`, `author_model`, `kind`).
**Deliverable.** `corpus/` committed as a versioned artifact + a content-fidelity report with the **drop rate** (pairs discarded for drift) stated up front.
**Gate.** Corpus committed with provenance; drop rate reported, not hidden.

## Phase 4 — Retrieval matrix & the primary result (H1, the diagonal) ☐
**Goal.** The headline number.
**Small experiment.** Full N×N author matrix + a human query row, retrieved with `e5-small`. **Primary estimand: the diagonal-vs-off-diagonal HIT gap**, per rank {1,4,6,10}, computed at the fact level with bootstrap CIs resampled over *facts*. Spearman ρ(shape-distance, HIT) is reported but explicitly **secondary/exploratory** — with 4–5 authors it has too few points to carry a headline.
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
**Deliverable.** `results/shape-cards/` + finalized `paper/PAPER.md`: H1/H2 verdicts (and the decomposition + illusion findings), the heatmap, the migration number, robustness, an honest limitations section, related work positioned against `EXPERIMENT.md` §7.
**Gate.** Paper states verdicts with CIs and limitations; null results reported as plainly as positive ones.

---

## Notes on sequencing

- **De-risk before scale.** Phases 1–2 are deliberately tiny and can both fail fast. Most of the cost (Phases 3–4) only happens after the pivot and the task discrimination are proven.
- **The diagonal is the spine.** Phases 4–6 all interrogate the same object (the self-retrieval advantage): measure it, decompose it, then try to explain it away. If Phase 4 shows no diagonal, Phases 5–6 change from "explain the effect" to "confirm the null and understand why the pilot suggested otherwise."
- **Decisions that live outside this file** and belong to Emil: the Anthropic API key + roster scope (full Claude set vs the MVP slice), the fidelity-judge vendor, and the final public repo name. All in `design/preregistration.md` §Open. (The big one — Claude as the primary author set — is already decided.)
