# Cross-dataset relations — #0 paraphrase vs #1 summarization

**Comparable unit:** `#0 core_local·default` ↔ `#1 core_local·free` — 3 same-vendor local models, own
voice, own-note recall, chance 1/3. #1-ctrl is #1-internal only (paraphrase has no ctrl twin).

## 1. Self-pick rises sharply with compression — but the rise is lexical (matched K=3)

| quantity | #0 paraphrase | #1 summarization | Δ |
|---|---|---|---|
| source length (median words) | 63 | 731 | ×11.6 |
| e5 self-pick | 0.498 [0.453,0.544] | 0.751 [0.711,0.791] | **+0.253** |
| bm25 self-pick | 0.436 [0.391,0.482] | 0.707 [0.664,0.749] | **+0.271** |
| residual (e5−bm25) | +0.062 [+0.002,+0.120] | +0.044 [-0.002,+0.089] | -0.018 |
| self-pick ÷ chance (e5) | 1.49× | 2.25× | |

**Read:** 12× more compression lifts e5 self-pick +0.253 and bm25 +0.271 — they
rise **together**, so the fingerprint that compression unlocks is **lexical** (word choice / what's kept).
The paraphrase-invariant residual stays small in both (+0.062 → +0.044). This is the reframe,
now clean and at matched K.

## 2. Claude-voice homogeneity holds in both datasets — but attenuates under summarization

| within-group style distance (z-basis incl. tones, both) | #0 paraphrase | #1 summarization |
|---|---|---|
| within-Claude | 7.09 | 8.60 |
| within-local | 8.52 | 9.13 |
| Claude − local | **-1.43** (Claude tighter) | **-0.53** (Claude still tighter) |

**Read:** the §8.2 caveat — Claude's natural voices cluster more tightly than the locals' — **holds in
both tasks** (-1.43 → -0.53), but the gap **shrinks by ~63%** under real
compression: given room to impose a summary voice, Claude's tiers diverge more than they do on a
1-sentence paraphrase. So the homogeneity is real but partly task-induced, weakening (not proving) the
harness-artifact reading of the within-Claude null. (#1 Claude = haiku/sonnet, 1 pair; #0 = 3 pairs — opus pending.)

## 3. Size behaves oppositely by task (both lean on the invalid 0.5B rung — flagged)

- #0 paraphrase: e5 self-pick vs log(size) r = **-0.04** (flat; residual is an inverted-U, peak ~3B).
- #1 summarization: e5 self-pick vs log(size) r = **+0.60** (rises — bigger models write more semantically distinct summaries).
- Caveat: qwen2.5:0.5b regurgitates (<2B summarization floor, 0004 Part 8); it anchors the small end of both. Trend excluding it is the honest read.

## 3b. Tone-matching is lexical in BOTH datasets (register alignment; chance ¼)

| tone-match self-pick | #0 paraphrase (passage-q) | #1 summarization (recall-q) |
|---|---|---|
| e5 | 0.492 | 0.642 |
| bm25 | 0.548 | 0.700 |
| residual (e5−bm25) | **-0.056** [-0.081,-0.031] | **-0.058** [-0.089,-0.027] |

**Read:** deliberately matching a note's register raises self-pick, but **bm25 ≥ e5 in both** —
the semantic embedder *discounts* the match. The residual is near-identical across tasks
(-0.056 vs -0.058): manufactured shape is lexical regardless of compression. (Query type
differs — #0 passage-derived, #1 note-recall — so compare the residual sign/size, not the raw rate.)

## 3c. Fidelity gate (M1, Fable-5 blinded) — the same-content premise is weaker for local models

| author | #1 faithful rate (free arm) |
|---|---|
| llama | 0.732 |
| qwen | 0.725 |
| gemma | 0.919 |
| haiku | 0.946 |
| sonnet | 0.973 |
| **pooled** | **0.859** |

**Read:** under real compression the LOCAL models drift on ~1/4 of summaries (llama/qwen ≈0.73)
while Claude stays high (≈0.95–0.97). This **corrects §6.1's unsupported 'local comparably high'**
and is a caveat on their self-pick: part of a local model's self-recall is recalling its own
*drifted* content. (#0 paraphrase barely compresses, so drift there is minimal — §6.1.)

## 3d. Authorship (M3): the human note is preferred lexically, not semantically (both datasets)

| human-note pick by human query (chance 0.25) | #0 | #1 |
|---|---|---|
| e5 | 0.353 | 0.460 |
| bm25 | 0.567 | 0.580 |
| residual | **-0.213** | **-0.120** |

**Read:** the human query prefers the human note above chance, but the preference is **lexical**
(bm25 > e5, residual < 0) in both datasets — consistent with §6.2: no *semantic* authorship bonus.

## 4. Per-fact relations (computed here for the first time — #1 free, per fact)

| relation | Spearman ρ | reading |
|---|---|---|
| compression ratio → e5 self-pick | -0.12 | do harder-compressed facts self-pick more? |
| compression ratio → bm25 self-pick | -0.12 | lexical version |
| e5 self-pick ↔ bm25 self-pick (per fact) | +0.38 | do both scorers pick the *same* facts' notes? high ρ = one shared (lexical) signal |

