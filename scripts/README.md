# scripts/

The pipeline. Empty until Phase 1 — code lands as each phase needs it, so nothing here is speculative scaffolding.

Planned modules (names may shift as they're built):

| Script | Phase | Does |
|--------|-------|------|
| `gen_corpus.py` | 1, 3 | each author rewrites each skeleton → note + query, blind, low-temp, with provenance |
| `fidelity.py` | 1, 3 | per-item content-fidelity check against the skeleton (non-author judge); reports drop rate |
| `distractors.py` | 2 | build + hardness-calibrate the fixed distractor pool |
| `retrieve.py` | 2, 4 | embed via `e5-small` (`query:`/`passage:` prefixes), fill the N×N HIT@k / MRR matrix |
| `stylometry.py` | 4 | function-word / length / punctuation / TTR → model×model shape-distance matrix |
| `analyze.py` | 4 | diagonal gap, fact-level paired bootstrap CIs, heatmap, mixed-effects summary |
| `decompose.py` | 5 | normalization ladder; re-measure the gap per rung |
| `reshape_test.py` | 6 | facet-preserving reshaping (shape-vs-facet) |
| `migration.py` | 7 | H2 migration drop + second-embedder / second-axis robustness |
| `shape_cards.py` | 8 | per-model shape cards for `results/shape-cards/` |

Generation recipe (see `design/preregistration.md` §3): **no sampling params** on the newer Claude authors (`temperature`/`top_p`/`top_k` 400 on Opus 4.7/4.8 and Sonnet 5), a low fixed temperature for the local Ollama authors, thinking suppressed, and only the final text captured (never reasoning). Because neither the API nor Ollama is bit-deterministic, the committed `corpus/` is the source of truth — these scripts regenerate it only on explicit request, not on every run. Dependencies will be pinned in `requirements.txt` (+ a DirectML variant for the AMD GPU) when the first script lands.
