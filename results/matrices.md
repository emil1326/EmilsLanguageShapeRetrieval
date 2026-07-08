# Retrieval matrices

## A. Cross-author retrieval (own natural query; corpus = author's notes + 8,828 hard negatives)

**HIT@1 (e5)** — diagonal = same author on both sides

| q \ note | human | opus | sonnet | haiku | llama | qwen | gemma |
|---|---|---|---|---|---|---|---|
| **human** | 0.887 | 0.887 | 0.880 | 0.867 | 0.840 | 0.887 | 0.867 |
| **opus** | 0.967 | 0.967 | 0.960 | 0.960 | 0.933 | 0.960 | 0.953 |
| **sonnet** | 0.973 | 0.980 | 0.973 | 0.967 | 0.940 | 0.953 | 0.967 |
| **haiku** | 0.933 | 0.947 | 0.933 | 0.947 | 0.933 | 0.920 | 0.933 |
| **llama** | 0.953 | 0.953 | 0.927 | 0.927 | 0.893 | 0.907 | 0.927 |
| **qwen** | 0.973 | 0.980 | 0.973 | 0.953 | 0.933 | 0.980 | 0.967 |
| **gemma** | 0.927 | 0.933 | 0.920 | 0.927 | 0.900 | 0.927 | 0.907 |

**HIT@5 (e5)**

| q \ note | human | opus | sonnet | haiku | llama | qwen | gemma |
|---|---|---|---|---|---|---|---|
| **human** | 0.980 | 0.993 | 0.967 | 0.980 | 0.947 | 0.987 | 0.967 |
| **opus** | 0.993 | 1.000 | 1.000 | 0.993 | 0.993 | 1.000 | 1.000 |
| **sonnet** | 0.993 | 1.000 | 1.000 | 0.993 | 1.000 | 0.993 | 1.000 |
| **haiku** | 0.987 | 0.993 | 1.000 | 0.993 | 0.993 | 1.000 | 1.000 |
| **llama** | 0.980 | 0.993 | 0.980 | 0.980 | 0.967 | 0.980 | 0.967 |
| **qwen** | 0.993 | 1.000 | 1.000 | 0.987 | 0.987 | 1.000 | 1.000 |
| **gemma** | 0.980 | 0.993 | 0.987 | 0.980 | 0.960 | 0.980 | 0.980 |

**MRR (e5)**

| q \ note | human | opus | sonnet | haiku | llama | qwen | gemma |
|---|---|---|---|---|---|---|---|
| **human** | 0.927 | 0.928 | 0.922 | 0.916 | 0.886 | 0.924 | 0.905 |
| **opus** | 0.978 | 0.981 | 0.976 | 0.973 | 0.958 | 0.972 | 0.974 |
| **sonnet** | 0.981 | 0.990 | 0.987 | 0.980 | 0.968 | 0.973 | 0.983 |
| **haiku** | 0.958 | 0.968 | 0.961 | 0.969 | 0.960 | 0.952 | 0.960 |
| **llama** | 0.966 | 0.970 | 0.949 | 0.947 | 0.924 | 0.937 | 0.943 |
| **qwen** | 0.983 | 0.988 | 0.983 | 0.969 | 0.956 | 0.986 | 0.980 |
| **gemma** | 0.949 | 0.959 | 0.947 | 0.952 | 0.929 | 0.950 | 0.941 |

## B. Same-content competition — cell = rate query-author (row) ranks note-author (col) #1 (only same content competes)

**Cross-family, e5 (recall queries)** — chance 0.333; diagonal = self-recall

| q \ note | llama | qwen | gemma |
|---|---|---|---|
| **llama** | 0.507 | 0.227 | 0.267 |
| **qwen** | 0.227 | 0.573 | 0.200 |
| **gemma** | 0.287 | 0.300 | 0.413 |

**Cross-family, BM25 (recall queries)**

| q \ note | llama | qwen | gemma |
|---|---|---|---|
| **llama** | 0.493 | 0.213 | 0.293 |
| **qwen** | 0.387 | 0.347 | 0.267 |
| **gemma** | 0.340 | 0.193 | 0.467 |

**Tone alignment, e5 (Claude, pooled)** — chance 0.25; diagonal = tone match

| q \ note | formal | casual | terse | franglais |
|---|---|---|---|---|
| **formal** | 0.711 | 0.149 | 0.140 | 0.000 |
| **casual** | 0.453 | 0.369 | 0.167 | 0.011 |
| **terse** | 0.489 | 0.240 | 0.251 | 0.020 |
| **franglais** | 0.233 | 0.049 | 0.082 | 0.636 |

**Tone alignment, BM25 (Claude, pooled)**

| q \ note | formal | casual | terse | franglais |
|---|---|---|---|---|
| **formal** | 0.700 | 0.193 | 0.100 | 0.007 |
| **casual** | 0.387 | 0.336 | 0.227 | 0.051 |
| **terse** | 0.282 | 0.224 | 0.436 | 0.058 |
| **franglais** | 0.138 | 0.073 | 0.069 | 0.720 |

**Within-Claude author, e5 (default, own passage-query)** — chance 0.333

| q \ note | opus | sonnet | haiku |
|---|---|---|---|
| **opus** | 0.307 | 0.340 | 0.353 |
| **sonnet** | 0.380 | 0.267 | 0.353 |
| **haiku** | 0.300 | 0.300 | 0.400 |
