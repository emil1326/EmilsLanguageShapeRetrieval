# Language-Shape Retrieval — Bare Findings

All numbers in this document are copied from `results/metrics.jsonl` (Dataset 1) and `results/answersumm/metrics.jsonl` plus `results/answersumm/fidelity.jsonl` (Dataset 2); ledger snapshots 33b3bdb, af5095d, 931f643. Every interval is a fact-level 10,000-resample bootstrap 95% CI. Scorers: e5 = multilingual-e5-small (semantic); BM25 = lexical baseline; residual = e5 - BM25. Local authors: llama = llama-3.2-3b, qwen = qwen-3.5-4b, gemma = gemma-4-e2b.

## Abstract

Two note tasks of 150 facts each were measured with the same retrieval metrics and scorers. Dataset 1 (#0): MS MARCO one-sentence passages (median 63 words), each rewritten by every author (paraphrase, ~1× compression), arm `default`. Dataset 2 (#1): AnswerSumm StackExchange threads (median 731 words), each summarized by every author to ~50 words (~11× compression), in arms `free` (from the source) and `ctrl` (from a shared neutral key-point list). Authors: Claude opus/sonnet/haiku (each in 5 registers), local llama/qwen/gemma, a qwen2.5 size ladder (0.5–14B), and a human reference note. Measurements: self-recall, tone alignment, authorship, stylometry, size ladder, compression; Dataset 2 adds a fidelity gate, per-author fidelity, a ctrl arm, and content divergence. Every self-pick is reported as e5, BM25, and residual = e5 - BM25. Top-line numbers: pooled six-author self-recall at K = 6 (chance 0.1667) is e5 0.3000 [0.2700, 0.3300] on #0 and e5 0.5078 [0.4754, 0.5403] on #1; at matched K = 3 core_local (chance 0.3333), e5 self-pick is 0.4978 (#0 default) vs 0.7511 (#1 free); pooled K = 6 residuals are +0.0489 (#0) and +0.0022 (#1).

## 1 · Dataset 1 — #0, MS MARCO paraphrase

Source: MS MARCO one-sentence passages, median 63 words, 150 facts. Task: each author rewrote every passage as a note (paraphrase, ~1× compression). Single arm: `default`.

### 1.1 Self-recall

Each author writes a recall query from its own note; the K same-content notes compete; the value is the rate at which the query ranks its own note first (chance 1/K). Roster `all` = six authors, K = 6, chance 0.1667. Arm: `default`.

| Author | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| opus | 0.1933 [0.1333, 0.2600] | 0.1467 [0.0933, 0.2067] | 0.0467 [-0.0333, 0.1267] | 150 |
| sonnet | 0.1933 [0.1333, 0.2600] | 0.1533 [0.1000, 0.2133] | 0.0400 [-0.0333, 0.1133] | 150 |
| haiku | 0.4067 [0.3267, 0.4867] | 0.5867 [0.5067, 0.6667] | -0.1800 [-0.2800, -0.0800] | 150 |
| llama | 0.3267 [0.2533, 0.4000] | 0.2200 [0.1533, 0.2867] | 0.1067 [0.0133, 0.2000] | 150 |
| qwen | 0.3800 [0.3000, 0.4600] | 0.1733 [0.1133, 0.2333] | 0.2067 [0.1267, 0.2867] | 150 |
| gemma | 0.3000 [0.2267, 0.3733] | 0.2267 [0.1600, 0.2933] | 0.0733 [-0.0133, 0.1600] | 150 |
| **pooled** | **0.3000 [0.2700, 0.3300]** | **0.2511 [0.2233, 0.2800]** | **0.0489 [0.0122, 0.0844]** | **900** |

| Roster, K = 3, chance 0.3333 | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| core_local (pooled) | 0.4978 [0.4533, 0.5444] | 0.4356 [0.3911, 0.4822] | 0.0622 [0.0022, 0.1200] | 450 |
| claude (pooled) | 0.4333 [0.3889, 0.4778] | 0.4422 [0.3956, 0.4889] | -0.0089 [-0.0667, 0.0467] | 450 |

Pooled six-author e5 self-pick is 0.3000 [0.2700, 0.3300] against chance 0.1667; the pooled residual is +0.0489.

### 1.2 Tone alignment

A register-X recall query competes among the four register notes of the same fact (K = 4, chance 0.25); the value is the rate at which it ranks the register-X note first (ledger subject `pooled`, query_type = passage).

| Scorer | Value [95% CI] | n |
|---|---:|---:|
| e5 | 0.4917 [0.4689, 0.5144] | 1800 |
| BM25 | 0.5478 [0.5250, 0.5711] | 1800 |
| residual (e5 - BM25) | -0.0561 [-0.0811, -0.0306] | 1800 |

The residual is -0.0561 [-0.0811, -0.0306].

### 1.3 Authorship

The human note and the three core_local notes for the same fact compete (K = 4, chance 0.25); the human-written query picks; the value is the rate at which the human note ranks first (subject `human_pick`). Arm: `default`.

| Scorer | Value [95% CI] | n |
|---|---:|---:|
| e5 | 0.3533 [0.2800, 0.4333] | 150 |
| BM25 | 0.5667 [0.4867, 0.6467] | 150 |
| residual (e5 - BM25) | -0.2133 [-0.3133, -0.1133] | 150 |

The residual is -0.2133 [-0.3133, -0.1133].

### 1.4 Stylometry

Surface-style z-distance between two authors' notes for the same fact (scorer `z_distance`, subject `mean`); sd is the ledger's per-roster standard deviation. Arm: `default`.

| Roster | Mean z-distance [95% CI] | sd | n |
|---|---:|---:|---:|
| within_claude_default | 7.0901 [6.7841, 7.3960] | 3.3110 | 450 |
| within_local_default | 8.5238 [8.1295, 8.9182] | 4.2680 | 450 |
| cross_family_default | 8.4391 [7.9643, 8.9139] | 4.1960 | 300 |

### 1.5 Size ladder

The five qwen2.5 sizes (0.5–14B) compete on the same fact (K = 5, chance 0.20); the value is each size's self-pick rate. The trend row is the Pearson r of self-pick against log(params); the ledger stores it as a point value over n = 5 sizes. Arm: `default`.

| Subject (K = 5, chance 0.20) | e5 | BM25 | n |
|---|---:|---:|---:|
| qwen2.5 0.5b | 0.4667 [0.3867, 0.5467] | 0.5000 [0.4200, 0.5800] | 150 |
| qwen2.5 1.5b | 0.5200 [0.4400, 0.6000] | 0.3467 [0.2733, 0.4267] | 150 |
| qwen2.5 3b | 0.5067 [0.4267, 0.5867] | 0.2667 [0.2000, 0.3400] | 150 |
| qwen2.5 7b | 0.4533 [0.3733, 0.5333] | 0.3933 [0.3133, 0.4733] | 150 |
| qwen2.5 14b | 0.4933 [0.4133, 0.5733] | 0.3867 [0.3067, 0.4667] | 150 |
| **trend: Pearson r vs log(params)** | **-0.0355** | **-0.3873** | **5** |

### 1.6 Compression

source is the median source length in words; note words is each author's median note length; ratio = source ÷ note. Arm: `default`.

| Author | Note words, median [95% CI] | Ratio, source ÷ note [95% CI] | n |
|---|---:|---:|---:|
| source (median words) | 63 [47.25, 81] | — | 150 |
| human | 63 [47.25, 81] | 1.0000 [1.0000, 1.0000] | 150 |
| opus | 51.5 [41.25, 64.75] | 1.1788 [1.1024, 1.2925] | 150 |
| sonnet | 41 [34, 50] | 1.5000 [1.3407, 1.7051] | 150 |
| haiku | 29 [23, 35.75] | 2.1342 [1.7943, 2.6818] | 150 |
| llama | 31 [24, 37.75] | 2.0000 [1.6099, 2.5681] | 150 |
| qwen | 45 [40, 54] | 1.3735 [1.1550, 1.5870] | 150 |
| gemma | 41 [32, 47] | 1.5298 [1.3352, 1.8291] | 150 |

## 2 · Dataset 2 — #1, AnswerSumm summarization

Source: AnswerSumm StackExchange threads, median 731 words, 150 facts. Task: each author summarized every thread to ~50 words (~11× compression). Two arms: `free` (from the source) and `ctrl` (from a shared neutral key-point list). Sub-blocks 2.1–2.6 use arm `free` and mirror 1.1–1.6; sub-blocks 2.7–2.10 are Dataset-2-only measurements.

### 2.1 Self-recall

Each author writes a recall query from its own note; the K same-content notes compete; the value is the rate at which the query ranks its own note first (chance 1/K). Roster `all` = six authors, K = 6, chance 0.1667. Arm: `free`.

| Author | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| opus | 0.4161 [0.3356, 0.4966] | 0.4094 [0.3356, 0.4899] | 0.0067 [-0.0872, 0.1007] | 149 |
| sonnet | 0.3624 [0.2886, 0.4430] | 0.4094 [0.3356, 0.4899] | -0.0470 [-0.1477, 0.0537] | 149 |
| haiku | 0.3960 [0.3154, 0.4765] | 0.4295 [0.3490, 0.5101] | -0.0336 [-0.1275, 0.0537] | 149 |
| llama | 0.5638 [0.4832, 0.6376] | 0.5235 [0.4430, 0.6040] | 0.0403 [-0.0604, 0.1409] | 149 |
| qwen | 0.6309 [0.5503, 0.7114] | 0.6309 [0.5503, 0.7047] | 0.0000 [-0.0805, 0.0805] | 149 |
| gemma | 0.6779 [0.6040, 0.7517] | 0.6309 [0.5503, 0.7047] | 0.0470 [-0.0403, 0.1342] | 149 |
| **pooled** | **0.5078 [0.4754, 0.5403]** | **0.5056 [0.4732, 0.5380]** | **0.0022 [-0.0358, 0.0403]** | **894** |

| Roster, K = 3, chance 0.3333 | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| core_local (pooled) | 0.7511 [0.7111, 0.7911] | 0.7067 [0.6644, 0.7489] | 0.0444 [-0.0022, 0.0889] | 450 |
| claude (pooled) | 0.5705 [0.5235, 0.6174] | 0.5772 [0.5324, 0.6242] | -0.0067 [-0.0626, 0.0492] | 447 |

Pooled six-author e5 self-pick is 0.5078 [0.4754, 0.5403] against chance 0.1667; the pooled residual is +0.0022.

### 2.2 Tone alignment

A register-X recall query competes among the four register notes of the same fact (K = 4, chance 0.25); the value is the rate at which it ranks the register-X note first (ledger subject `pooled`, query_type = recall).

| Scorer | Value [95% CI] | n |
|---|---:|---:|
| e5 | 0.6728 [0.6511, 0.6944] | 1800 |
| BM25 | 0.7461 [0.7261, 0.7661] | 1800 |
| residual (e5 - BM25) | -0.0733 [-0.0983, -0.0489] | 1800 |

The residual is -0.0733 [-0.0983, -0.0489].

### 2.3 Authorship

The human note and the three core_local notes for the same fact compete (K = 4, chance 0.25); the human-written query picks; the value is the rate at which the human note ranks first (subject `human_pick`). Arm: `free`.

| Scorer | Value [95% CI] | n |
|---|---:|---:|
| e5 | 0.4600 [0.3800, 0.5400] | 150 |
| BM25 | 0.5800 [0.5000, 0.6600] | 150 |
| residual (e5 - BM25) | -0.1200 [-0.2133, -0.0333] | 150 |

The residual is -0.1200 [-0.2133, -0.0333].

### 2.4 Stylometry

Surface-style z-distance between two authors' notes for the same fact (scorer `z_distance`, subject `mean`); sd is the ledger's per-roster standard deviation. Arm: `free`.

| Roster | Mean z-distance [95% CI] | sd | n |
|---|---:|---:|---:|
| within_claude_default | 8.9858 [8.7246, 9.2470] | 2.8200 | 448 |
| within_local_default | 9.2127 [8.9450, 9.4805] | 2.8980 | 450 |
| cross_family_default | 9.9862 [9.5967, 10.3757] | 3.4420 | 300 |

### 2.5 Size ladder

The five qwen2.5 sizes (0.5–14B) compete on the same fact (K = 5, chance 0.20); the value is each size's self-pick rate. The trend row is the Pearson r of self-pick against log(params); the ledger stores it as a point value over n = 5 sizes. Arm: `free`.

| Subject (K = 5, chance 0.20) | e5 | BM25 | n |
|---|---:|---:|---:|
| qwen2.5 0.5b | 0.5867 [0.5067, 0.6667] | 0.6600 [0.5867, 0.7333] | 150 |
| qwen2.5 1.5b | 0.6000 [0.5200, 0.6800] | 0.5667 [0.4867, 0.6467] | 150 |
| qwen2.5 3b | 0.5067 [0.4267, 0.5867] | 0.3533 [0.2800, 0.4333] | 150 |
| qwen2.5 7b | 0.6667 [0.5933, 0.7400] | 0.5667 [0.4867, 0.6467] | 150 |
| qwen2.5 14b | 0.7000 [0.6267, 0.7733] | 0.5933 [0.5133, 0.6733] | 150 |
| **trend: Pearson r vs log(params)** | **0.6017** | **-0.2131** | **5** |

### 2.6 Compression

source is the median source length in words; note words is each author's median note length; ratio = source ÷ note. Arm: `free`. The ledger contains no opus compression row for this dataset.

| Author | Note words, median [95% CI] | Ratio, source ÷ note [95% CI] | n |
|---|---:|---:|---:|
| source (median words) | 731 [587, 912.75] | — | 150 |
| human | 85 [58.25, 114.75] | 8.2146 [6.5522, 12.0200] | 150 |
| opus | — (no ledger row) | — | — |
| sonnet | 65 [62, 73] | 11.1207 [8.5806, 13.4545] | 149 |
| haiku | 50 [46, 53.75] | 15.0100 [11.7849, 18.0767] | 150 |
| llama | 56 [51, 64] | 13.0235 [10.1102, 15.9745] | 150 |
| qwen | 66 [58, 73] | 11.3358 [8.8726, 13.6477] | 150 |
| gemma | 51 [47.25, 55] | 14.4819 [11.5885, 18.0000] | 150 |

### 2.7 Fidelity gate *(Dataset 2 only)*

self_recall_gated repeats the core_local K = 3 free-arm self-recall after dropping every fact where any competitor's note is fidelity-flagged unfaithful: 76 facts kept, 74 dropped (subject `pooled`).

| Condition (core_local, free, K = 3, pooled) | e5 | BM25 | Residual (e5 - BM25) | Facts | n |
|---|---:|---:|---:|---:|---:|
| ungated | 0.7511 [0.7111, 0.7911] | 0.7067 [0.6644, 0.7489] | 0.0444 [-0.0022, 0.0889] | 150 | 450 |
| gated (fidelity-clean facts only) | 0.6974 [0.6360, 0.7544] | 0.6667 [0.6053, 0.7281] | 0.0307 [-0.0351, 0.0965] | 76 (74 dropped) | 228 |
| **gated - ungated** | **-0.0537** | **-0.0400** | **-0.0137** | — | — |

### 2.8 Per-author fidelity *(Dataset 2 only)*

Faithful-rate per author on the free arm, from the per-note verdicts in `results/answersumm/fidelity.jsonl` (149 notes judged per author). The file contains rows for five authors; there are no opus rows.

| Author | Faithful rate | Faithful / notes judged |
|---|---:|---:|
| sonnet | 0.9732 | 145 / 149 |
| haiku | 0.9463 | 141 / 149 |
| llama | 0.7315 | 109 / 149 |
| qwen | 0.7248 | 108 / 149 |
| gemma | 0.9195 | 137 / 149 |
| **pooled** | **0.8591** | **640 / 745** |

### 2.9 Ctrl-arm self-recall *(Dataset 2 only)*

The same self-recall measurement as 2.1, on arm `ctrl` (notes written from a shared neutral key-point list instead of the source).

| Author | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| opus | 0.3154 [0.2416, 0.3893] | 0.3490 [0.2752, 0.4228] | -0.0336 [-0.1342, 0.0671] | 149 |
| sonnet | 0.2752 [0.2013, 0.3490] | 0.4094 [0.3289, 0.4899] | -0.1342 [-0.2215, -0.0470] | 149 |
| haiku | 0.4631 [0.3826, 0.5436] | 0.4027 [0.3289, 0.4832] | 0.0604 [-0.0403, 0.1611] | 149 |
| llama | 0.5705 [0.4899, 0.6510] | 0.4899 [0.4094, 0.5705] | 0.0805 [-0.0134, 0.1745] | 149 |
| qwen | 0.6040 [0.5235, 0.6846] | 0.6779 [0.6040, 0.7517] | -0.0738 [-0.1745, 0.0268] | 149 |
| gemma | 0.6174 [0.5369, 0.6913] | 0.5503 [0.4698, 0.6309] | 0.0671 [-0.0201, 0.1477] | 149 |
| **pooled** | **0.4743 [0.4418, 0.5078]** | **0.4799 [0.4474, 0.5123]** | **-0.0056 [-0.0459, 0.0347]** | **894** |

| Roster, K = 3, chance 0.3333 | e5 | BM25 | Residual (e5 - BM25) | n |
|---|---:|---:|---:|---:|
| core_local (pooled) | 0.7356 [0.6956, 0.7756] | 0.7067 [0.6644, 0.7489] | 0.0289 [-0.0200, 0.0778] | 450 |
| claude (pooled) | 0.4944 [0.4497, 0.5391] | 0.5078 [0.4609, 0.5526] | -0.0134 [-0.0716, 0.0470] | 447 |

### 2.10 Content divergence *(Dataset 2 only)*

Entity/number Jaccard overlap across the three core_local notes for the same fact, per arm (scorer `jaccard`, subject `mean`).

| Arm | Jaccard mean [95% CI] | n |
|---|---:|---:|
| free | 0.2339 [0.0000, 0.5626] | 150 |
| ctrl | 0.2892 [0.0000, 0.6206] | 150 |

## 3 · The two datasets in relation

Comparison rule: self-pick is compared only at matched competition size — roster core_local, K = 3; Dataset 1 arm `default` ↔ Dataset 2 arm `free`. Δ is computed as the #1 value minus the #0 value.

### 3.1 Matched-K comparison (core_local, K = 3)

| Quantity (core_local, K = 3) | #0 default | #1 free | Δ (#1 - #0) |
|---|---:|---:|---:|
| source length (median words) | 63 | 731 | +668 |
| e5 self-pick | 0.4978 [0.4533, 0.5444] | 0.7511 [0.7111, 0.7911] | +0.2533 |
| BM25 self-pick | 0.4356 [0.3911, 0.4822] | 0.7067 [0.6644, 0.7489] | +0.2711 |
| residual (e5 - BM25) | 0.0622 [0.0022, 0.1200] | 0.0444 [-0.0022, 0.0889] | -0.0178 |
| e5 self-pick, fidelity-gated (#1 only) | — | 0.6974 [0.6360, 0.7544] | — |
| BM25 self-pick, fidelity-gated (#1 only) | — | 0.6667 [0.6053, 0.7281] | — |
| residual, fidelity-gated (#1 only) | — | 0.0307 [-0.0351, 0.0965] | — |

Fidelity-gated rows exist only for Dataset 2 (76 clean facts, n = 228).

### 3.2 Per-author residual, #0 `all` vs #1 `all` (K = 6)

Each author's residual (e5 - BM25) in the six-author competition, on both datasets, and the difference between them.

| Author (roster all, K = 6) | #0 default residual | #1 free residual | Δ (#1 - #0) |
|---|---:|---:|---:|
| opus | 0.0467 [-0.0333, 0.1267] | 0.0067 [-0.0872, 0.1007] | -0.0400 |
| sonnet | 0.0400 [-0.0333, 0.1133] | -0.0470 [-0.1477, 0.0537] | -0.0870 |
| haiku | -0.1800 [-0.2800, -0.0800] | -0.0336 [-0.1275, 0.0537] | +0.1464 |
| llama | 0.1067 [0.0133, 0.2000] | 0.0403 [-0.0604, 0.1409] | -0.0664 |
| qwen | 0.2067 [0.1267, 0.2867] | 0.0000 [-0.0805, 0.0805] | -0.2067 |
| gemma | 0.0733 [-0.0133, 0.1600] | 0.0470 [-0.0403, 0.1342] | -0.0263 |
| **pooled** | **0.0489 [0.0122, 0.0844]** | **0.0022 [-0.0358, 0.0403]** | **-0.0467** |
