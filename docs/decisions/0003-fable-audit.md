# 0003 — Fable audit: the "illusion" proof is invalid; corrected direction

**Date:** 2026-07-07
**Status:** accepted. The paper's §6.7 "illusion" *proof* is retracted; the narrower, valid finding + the corrected instrument are below. Audit scripts preserved in this folder (`quartet_test.py`, `rerun_matrix.py`, `analyze_records.py`, `text_checks.py`, `*.json`).

## How
An independent adversarial audit by **Fable-5** (given the repo, not the author's analysis). It reproduced every number exactly (residual −0.111 ✓), cleared several suspicions (no BM25 tie-break artifact; hard-negative mining did NOT selectively target human queries — max-cos symmetric across authors), then attacked the **inference**, which fails.

## What's invalid (retract from §6.5/§6.7)
1. **The negative residual is a scale artifact.** Additive gaps compared at very different operating points (e5 gap +0.084 on a 0.878 baseline; BM25 +0.196 on 0.631). On the **log-odds scale — which `design/metrics.md` preregisters and which was never run — the residual flips to +0.24** (relative-headroom +0.16). In error-rate terms a model query cuts e5's error 3.2× vs BM25's 2.1× → e5's advantage is proportionally *larger*. A significantly-negative additive residual licenses nothing.
2. **Self-contradiction.** §6.5 calls a negative residual "mechanical, not a result"; §6.7 calls the same construction "the central result." The residual is one-sided: positive would evidence shape; negative is expected under both hypotheses.
3. **The "no self-preference" null used a degenerate probe** — model queries at 0.95 e5-cosine (the exact figure that voided §6.2), at HIT@1 ceiling, single-family. `metrics.md` pre-committed never to present this as evidence of absence.
4. **"MRR has no ceiling" is false** — hard-corpus MRR is *more* compressed than HIT@1 (gap consumes 71% of headroom).
5. **The motivating scenario was never tested.** All model queries were written **from the human gold passage**, not from the model's own note; token-coverage of the query points *toward* the gold (opus 0.809) and *away* from its own note (0.782) — the design suppresses the very self-alignment it tests.

## What is valid (the quartet test — same-content competition, ceiling- & informativeness-free)
Each author's query must pick its OWN rewrite from the 3 same-content rewrites (chance = 1/3):
- **e5 self-pick 0.324 [0.281, 0.368] = chance**; paired self-vs-other-query −0.014 [−0.056, +0.030] → **no geometric self-preference even where phrasing is the only signal.**
- **BM25 self-pick 0.365; paired +0.048 [+0.007, +0.088] — significantly positive** (haiku 0.541) → **a real, hidden *lexical* self-preference the study never surfaced, which e5 erases.**

## Honest headline (replaces "the shape is an illusion")
**There is a real lexical self-preference; the semantic embedder (e5) neutralizes it; the geometric effect in the motivating own-note recall scenario is still open.** Emil's density intuition was directionally right (the corpus regime couldn't express shape); the limit of "denser" is same-content competition, and there no geometric effect hides — but own-note-derived queries, cross-family authors, and a second embedder remain genuinely untested.

## The definitive corrected run (in progress)
1. **Own-note-derived queries** — each model writes its recall query FROM ITS OWN NOTE, blind to the passage (the real "recall what I wrote" scenario). *(Local cross-family gen via Ollama underway.)*
2. **Same-content competition** as the primary instrument (quartet), not different-fact retrieval.
3. **Cross-family authors** (gemma/qwen/llama) + **manufactured shape** via linguistic-style instructions — real divergence, unlike single-family Claude.
4. **Mixed-effects logistic (logit link)** per `metrics.md`, not additive residual.
5. **A planted style-transfer positive control** — prove the instrument can detect a real effect before trusting a null.
6. **Second embedder** — `nomic-embed-text` (cached locally) for robustness.
