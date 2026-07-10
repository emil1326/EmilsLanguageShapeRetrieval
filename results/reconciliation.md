# Reconciliation — every claimed number recomputed from the committed corpus

**Date:** 2026-07-09 · **git:** 33b3bdb (working tree) · **retriever:** e5-small CPU · **seed:** 20260707 · 10k bootstrap.

Purpose (Emil, 2026-07-09): the collected data "may be erroneous, and its shape doesn't make
sense." This file recomputes **every number on the page** cleanly from the raw notes/queries and
puts it next to what the paper/report claim. It is the seed of the never-overwrite metrics ledger:
nothing here is regenerated — only re-derived from committed data.

**Bottom line.** The #0 paraphrase core (§6.2–6.5) reproduces **exactly**. The entire #1 /
summarization-reframe / stylometry layer either **drifted in the committed file** or **fails to
reproduce**, in every case because *new authors/notes were written into shared files that other
calculations read* — changing a competition's K or a stylometry z-basis silently. Nothing is
fabricated and nothing is lost: the raw notes exist, so every number recomputes once inputs are
frozen and **K is pinned per comparison**.

---

## Tier 1 — reproduces EXACTLY (the #0 paraphrase core; trustworthy)

| § | quantity | claimed | recomputed | ✓ |
|---|---|---|---|---|
| 6.4 | self-recall pooled residual | +0.049 [.012,.084] | +0.049 [.012,.084] | ✅ |
| 6.4 | per-model residual (qwen/llama/gemma/opus/sonnet/haiku) | +.207/+.107/+.073/+.047/+.040/−.180 | identical | ✅ |
| 6.4 | within-Claude pooled residual | −0.009 [−.067,.047] | −0.009 | ✅ |
| 6.4 | cross-family (local) pooled | e5 .498 / bm25 .436 / +0.062 [.002,.120] | identical | ✅ |
| 6.4 | full 6×6 who-picks-whose (e5) | (grid) | identical | ✅ |
| 6.4 | tone alignment H2 pooled residual | −0.056 [−.081,−.031] | −0.056 | ✅ |
| 6.4 | size ladder 0.5/1.5/3/7/14B residual | −.033/+.173/+.240/+.060/+.107 | identical | ✅ |
| 6.5 | tone-interference gap table (e5+bm25, random+hard, all N) | (table) | identical to 3 dp | ✅ |

## Tier 2 — REAL but the committed FILE drifted (K mismatch)

| § | quantity | claimed (paper) | committed file now | truth |
|---|---|---|---|---|
| 6.8 | #1 free self-pick | e5 **0.751** / bm25 0.707 / +0.044 | **0.558** / 0.557 / +0.001 | paper number reproduces **exactly at trio K=3**; file drifted to 5-author **K=5** when haiku+sonnet were added (chance .333→.20, mechanically lowers the raw rate) |
| 6.8 | #1 ctrl self-pick | e5 **0.736** / bm25 0.704 / +0.031 | **0.541** / 0.530 / +0.011 | same — reproduces at trio K=3 |

**Fix:** pin K. Keep **trio K=3** as the #0-comparable number; report the 5-author K=5 competition
separately and labeled. The honest cross-dataset jump is **#0 local trio 0.498 → #1 free trio 0.751**
(both K=3, both own-voice) — it survives at matched K.

## Tier 3 — WRONG number

| § | quantity | claimed | truth | note |
|---|---|---|---|---|
| 6.8 | reframe baseline row: #0 paraphrase | bm25 **0.43** / resid **+0.069** | bm25 **0.436** / resid **+0.062** | typo; 0.43/+0.069 appears in no data file |

## Tier 4 — does NOT reproduce (contaminated input basis)

| § | quantity | claimed | recomputed | cause |
|---|---|---|---|---|
| 8.2 | stylometry within-Claude / within-local | 7.09 / 8.52 | **6.70 / 7.92** | qwen2.5 size-ladder notes appended into `local_notes.jsonl` → z-score basis shifted |
| 6.8 | M12 content-divergence free / ctrl | 0.234 / 0.289 | **0.219 / 0.267** | 5-author vs 3-author pairwise mean |

## Tier 5 — provenance defect (matrix-based results: §6.2 authorship, §6.3 findability)

The paper's §6.2 number and §6.3 grid are **mutually consistent** (both from a 7-author matrix
where all same-content notes score ~0.87 among hard negatives → human-note advantage ≈ +0.019 ≈ the
cited +0.011). But **neither reproduces from the script §9 cites**, and there are three different
matrix computations in the repo giving three different answers for the same quantity:

| source | roster | human-note e5 advantage, HIT@1 | note |
|---|---|---|---|
| paper §6.2 / §6.3 | 7-author | **≈ +0.011–0.019 (n.s.)** | the reported result; likely from `matrix_full.py` (per the 0.6.1 changelog) |
| committed `retrieval_matrix.py` | 4-author | **+0.252** (human 0.887 vs AI ~0.635) | different corpus construction; AI notes score ~0.63 not ~0.87 |
| committed `retrieval_public.py` | 4-author, 3005 random pool | **+0.176** | easy pool; would *reverse* the "no semantic preference" conclusion |

**Findings:** (1) §9 mis-cites the scripts for both §6.2 and §6.3. (2) The authorship result is
**pool-dependent** — ~null on hard negatives, strongly positive on the easy pool — which the text
does not flag. **Resolution:** §6.3 is being cut to a one-line note (Emil); §6.2 must be re-pinned to
the exact script + pool during the rebuild and the pool-dependence stated. Do **not** trust the
current §6.2 wording until re-pinned.

---

## Cause summary + reorg implications

Every Tier 2–4 defect is one failure mode: **writing into a shared file that another calculation
reads.** Consequences: competition K changed under the self-pick metric (Tier 2); z-basis changed
under stylometry (Tier 4). The reorganization directly fixes this:

1. **Split inputs** — size-ladder + orphan notes leave the core-author files; each calculation reads
   a frozen, single-purpose input.
2. **Pin roster + chance per computation** — adding an author never silently changes another
   comparison's K.
3. **Append-only ledger** — one row per computed number (value, CI, n, scorer, arm, K, script,
   input files); never overwrite a relevant result.
4. **Comparable unit stated** — cross-dataset self-pick compared only at matched K (#1-free ↔ #0).
