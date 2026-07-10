# 0005 — Reconciliation, pinned engine, and dataset parity

**Status:** accepted (2026-07-09) · **Extends 0004** (multi-dataset engine); acts on the third audit.

## Context

After dataset #1 (AnswerSumm summarization) was added and the study "reframed" around raw
self-pick, the commissioner's read was: *the collected data may be erroneous, and its shape does
not make sense — the calculations are not the same across the two datasets, results were
overwritten, and the report highlights things it shouldn't.* A held-out **Fable-5 audit** and a
full **reconciliation pass** confirmed it. This record fixes the cause, not the symptoms.

## Part 1 — The Fable audit (third adversarial audit, after 0002/0003)

Verdict: **the #0 paraphrase core is trustworthy** (every number reproduced by an independent
recompute); **the #1 / reframe / stylometry layer is not presentation-ready.** Load-bearing findings:

- **Wrong headline baseline** — §6.8 quoted the #0 residual as BM25 0.43 / +0.069; the true value
  is **0.436 / +0.062** (appears in no data file — a typo in the most prominent chart).
- **"self-pick" ≠ "authorial fingerprint"** — the recall query is generated *from the note it must
  find*, so a high self-pick is partly note→query derivation, not voice. The passage-query control
  already collapses to chance, showing voice-alone contributes little. Wording overclaims.
- **Presentation shows only the favorable arm** (free, e5) for the new cross-family/size charts;
  the ctrl arm and BM25 tell a muddier story. The report **outlined the Opus/Haiku diagonal cells**
  as if they carried a result they don't, on **#0** data with no #1 equivalent.
- **Non-reproducing numbers** — the trio self-pick (0.751), stylometry (7.09/8.52) and M12 (0.234)
  no longer reproduced from the committed scripts, because rosters/inputs were mutated in place.

## Part 2 — Reconciliation verdict (`results/reconciliation.md`)

Every number on the page was recomputed from the committed corpus. Five tiers:

1. **Reproduces exactly** — #0 self-recall (pooled +0.049, every per-model residual), tone (−0.056),
   size ladder, interference. The original paraphrase study is solid.
2. **Real but the file drifted** — #1 self-pick free **0.751** / ctrl **0.736** reproduce *exactly at
   trio K=3* (their true config); the committed script had silently grown to 5 authors (K=5 → 0.558).
   Paper right, file wrong.
3. **Wrong** — the §6.8 baseline (0.43/+0.069 → **0.436/+0.062**).
4. **Contaminated basis** — stylometry (7.09/8.52) and M12 (0.234/0.289) shifted because size-ladder
   notes were appended into files those metrics read. Pinning the roster/z-basis **restores** them.
5. **Provenance defect** — §6.2/§6.3 (authorship, findability) do not reproduce from the scripts §9
   cites; three matrix computations give three answers. The authorship result is **pool-dependent**.

**Root cause (one failure mode):** *writing new authors/notes into shared files that other
calculations read* — changing a competition's K or a stylometry z-basis silently.

## Part 3 — Decisions (commissioner, 2026-07-09)

- **The "easy" findability test (§6.3) is removed** — it sits at ~0.9, cannot show shape by
  construction, and was given misleading co-equal billing. Replaced by a one-line note that it was a
  mistake. (No distractor pool is mined for #1.)
- **Full parity** — every calculation is run **identically** on both datasets. #1 lacked tone +
  within-Claude arms, so those are **generated** (Part 5), rather than the sets being left unequal.

## Part 4 — The reorganization

**Pin-not-split.** Raw notes/recall files stay **append-only** (the real never-overwrite guarantee).
One engine, `scripts/analyze.py`, computes the whole metric set with **every roster / K / z-basis
declared explicitly**, so adding an author can never again silently change another comparison. It
reproduced #0 to the decimal and **restored** the broken stylometry by pinning the z-basis.

- **Append-only ledger** — `results/<dataset>/metrics.jsonl`, one row per number (value, CI, n,
  scorer, arm, K, chance, git sha, input files). Upsert-safe: a partial re-run never nukes the rest.
  This is the "everything computed, and never overwrite a relevant result" object.
- **Canonical rosters** — `core_local` (llama/qwen/gemma) is the ONLY cross-dataset-comparable
  roster; `claude`, `all`, `ladder`, `tones` pinned per dataset; `qwen3.5:9b` orphan is `excluded`.
- **Cross-dataset relation layer** — `scripts/cross_dataset.py` → `results/cross_dataset.md`. The
  section that puts the datasets *in relation* (designed for N datasets).

**The comparable unit (non-negotiable):** self-pick is compared only at **matched K**, same roster,
natural-voice arm: `#0 core_local·default` ↔ `#1 core_local·free`. #1-ctrl has no #0 twin
(paraphrase has no shared-keypoints arm) → reported #1-internal only, never mapped to #0.

**Relations computed for the first time:** self-pick vs compression (matched K); stylometry Claude/
local flip across tasks; size-trend sign flip; per-fact compression→self-pick and e5↔bm25 agreement;
human-vs-AI authorship on both datasets (the #1 human note was previously unused).

## Part 5 — Generation for parity

Tone registers (formal/casual/terse/franglais — byte-identical to #0's `gen_local.py` STYLES),
applied to the **summarization** task, generated for **haiku + sonnet** on all 150 #1 sources via a
lean Claude workflow (`scripts/build_tone_wf.py` → Workflow → `scripts/ingest_tone_wf.py`), plus a
Fable fidelity pass. Opus remains ask-first (so #1 within-Claude is haiku/sonnet, K=2 — a documented
gap vs #0's K=3, not a hidden one). Once ingested, M6/M7/M9 + fidelity run through the same engine.

## Part 6 — Presentation consequences (for the rebuild)

Report + paper lead with the cross-dataset relation layer, then per-dataset **identical** tables;
§6.3 cut to one line; the 0.436 baseline corrected; the Opus/Haiku outline removed; every cell
labeled by dataset + arm + scorer; "authorial fingerprint" softened to what the controls support.
The audit trail (0002/0003 + this record + `reconciliation.md`) is part of the evidence.
