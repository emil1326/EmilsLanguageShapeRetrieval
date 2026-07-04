# 0002 — Pilot audit (independent) & method corrections

**Date:** 2026-07-04
**Status:** accepted — the Phase-2 pilot numbers are **void**; corrections below are mandatory before any retrieval number is trusted.

## How this audit was done

The retrieval smoke test (`scripts/pilot_retrieval.py`, `results/pilot/smoke.json`) was audited by **two independent adversarial subagents** (Opus + Sonnet, clean-room, given the files but **not** the author's own analysis — to avoid self-audit bias, per Emil). Both re-ran the pipeline and computed checks the original omitted (bootstrap CI, a lexical baseline, per-author breakdown). Their findings converge and are more severe than the author's self-audit — a self-audit is biased toward its own work; independent subagents are the standard going forward.

## Findings (pilot numbers are uninterpretable)

1. **BLOCKER — no effect above noise.** Self-vs-other HIT@1 gap = **+0.028 = one retrieval / 36**. Per author: **opus gap 0.00, haiku gap 0.00** (0.833 regardless of note-author), **only sonnet moves, by one item**. Fact-level bootstrap 95% CI = **[0.000, +0.083]** — includes zero. The script printed point estimates only; `smoke.json` stored just per-cell means, so the preregistered paired bootstrap (§4) couldn't even be reconstructed post hoc.
2. **BLOCKER — the "residual beyond lexical overlap" claim is falsified.** A pure token-overlap ranker (no embeddings) reproduces the **exact same +0.028 gap** (self 0.806 / other 0.778). e5's geometry contributes **no residual**. The study's headline framing is contradicted by its own data.
3. **BLOCKER — distractor pool is broken.** (a) The code's promised "exclude source notes" filter was **never implemented** (`random.sample(vault,…)`), so **4/12 facts' verbatim source notes leaked into the distractors**. (b) 150/150 distractors are **franglais** while all notes/queries are **English** → the retriever separates on *language*, producing the near-ceiling scores the design itself calls fatal. (This confound is symmetric across query-authors, so it wrecks absolute numbers + the human condition, not the diagonal per se.)
4. **MAJOR — content was not held fixed.** Notes vary in length and add different information per author (haiku terse, opus/sonnet verbose; some add actions the skeleton didn't have). "Shape" is confounded with per-author verbosity/register — which, given #2, *is* the measured effect. The pivot is both unverified and partly false.
5. **MAJOR — the human is a structural FLOOR, not the "honest ceiling."** The corpus is 100% AI-authored notes, so a human query can never hit a same-author diagonal; plus human-prompt queries are deliberately vague and cover only 9/12 facts. "Human retrieves worse" conflates authorship with query informativeness/vagueness.
6. **MAJOR — query-informativeness confound.** Terse queries (haiku) score flat across all note-authors — the opposite of a shape-match prediction. Query length/specificity travels with the author and is never controlled.
7. **MAJOR — mismatched comparison groups.** Model-self (12 facts) vs human (9 facts) compared directly; never matched-subset / paired within fact (violates `metrics.md`).
8. **MAJOR — content-fidelity gate never run** (prereg §7). Without it a retrieval difference is indistinguishable from a content difference.
9. **MINOR — single seed / single draw; `parse_md` splits on `---` (mangles bodies containing it); `KS` computes 4/6/10 but only 1 & 6 reported.**

## Mandatory corrections (before any retrieval number is trusted)

1. **Self-distraction corpus.** Retrieve the target note from the note-author's **own full set of notes about the other facts** — no external vault pool. Kills contamination + language mismatch **by construction** (same author, language, condition, different fact). This is also the realistic memory store. Diverges from the brief's "shared fixed distractor pool"; documented here because the brief didn't anticipate the language/register confound.
2. **Scale so it self-distracts.** 12 facts saturate. Need **hundreds** of facts.
3. **Lexical control is mandatory (BM25).** Run e5 **and** BM25; the only defensible shape claim is the **residual = e5 author-effect − BM25 author-effect**, with a CI. If they're equal, it's lexical, not shape. (Sibling repo has BM25.)
4. **Fidelity gate FIRST.** Run the blinded Fable-5 content-fidelity check and report the drop rate **before** retrieval; drop drifted notes.
5. **Statistics.** Store per-fact 0/1 hits; report paired bootstrap CIs resampled over facts (§4); matched-subset comparisons only; multiple distractor seeds.
6. **Register/informativeness control.** Report HIT as a function of query length/specificity, or length-match; otherwise a "shape" residual is unattributable.
7. **Human condition.** To claim a human ceiling you'd need human-authored notes matched to human queries — otherwise drop the "ceiling" framing; the human row is a query-shape probe, not a ceiling.

## Honest expectation (stated before the corrected run)

At pilot scale/setup the pure-shape self-retrieval effect is **null**, and the only visible gaps are lexical/informativeness/language. The corrected run (self-distraction + scale + BM25 residual + fidelity gate) will either surface a small real residual or **confirm the null** — which the prereg (§9) pre-committed to as a legitimate, reportable finding ("the mira-core gradient was a small-sample/single-family artifact"). The **custom-lang alignment** hypothesis (does a user's style guide pull the notes toward the user's query shape, as a residual over BM25) remains the most interesting still-open angle.
