# results/

| File | What it is | Made by |
|---|---|---|
| `metrics.jsonl` | Ledger for #0 (paraphrase), one row per number | `scripts/analyze.py msmarco` |
| `answersumm/metrics.jsonl` | Ledger for #1 (summarization) | `scripts/analyze.py answersumm` |
| `robustness.md`, `robustness.jsonl` | Second embedder, intervals that resample facts, direct contrasts, BM25 ties | `scripts/robustness.py` |
| `harness_control.md`, `harness_control.jsonl` | The Claude notes from Claude Code against the same ones from the bare API | `scripts/harness_control.py` |
| `newer_models.md`, `newer_models.jsonl` | Opus 5.5, Sonnet 5.5, Haiku 5.5 and Fable 5.2 against the previous models | `scripts/newer_models.py` |
| `cross_dataset.md`, `cross_dataset.json` | The two datasets side by side (e5 and BM25) | `scripts/cross_dataset.py` |
| `analysis_interference.json` | Can a matching tone hide the right note? | `scripts/analysis_interference.py` |
| `fidelity_public.jsonl`, `answersumm/fidelity.jsonl` | Blinded fidelity verdicts for #0 and #1 | Claude Fable 5 as judge |
| `reconciliation.md` | Every number recomputed after the third audit (July 2026) | |

The other files (`report*.html`, `matrices.md`, `retrieval_*`, `analysis_*`, `pilot/`) belong to earlier stages and are kept for the record. Where they disagree with [`../paper/PAPER_final.md`](../paper/PAPER_final.md), the final paper is right.

The `git` field of the ledgers and the hash in `reconciliation.md` are from before the December 2026 history rewrite. [`../paper/README.md`](../paper/README.md) maps them to today's commits.

In the ledgers, the interval of a `pooled` row resamples author-by-fact trials. The final paper uses the intervals from `robustness.jsonl`, which resample whole facts.
