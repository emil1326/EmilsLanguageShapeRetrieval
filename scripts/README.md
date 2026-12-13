# scripts/

## Analysis (what the paper uses)

| Script | Does |
|---|---|
| `fetch_msmarco.py` | Downloads the 150 MS MARCO passages from their IDs. Run it once, before anything on #0. Add `--pools` for the older retrieval scripts. |
| `englib.py` | Paths, BM25, bootstrap, e5. The repo and cache paths are at the top: change them for your machine. |
| `analyze.py` | The whole metric set for one dataset, with every roster pinned. Writes the ledger. |
| `robustness.py` | Second embedder (nomic through Ollama), fact-clustered intervals, direct contrasts, BM25 ties. |
| `harness_control.py` | Claude Code notes against bare API notes. |
| `newer_models.py` | The previous Claude models against the 5.5 ones, with and without Fable 5.2. |
| `cross_dataset.py` | Puts the two datasets side by side. |
| `analysis_interference.py`, `interference_margins.py` | The tone-as-a-hazard test. |

## Generation

`engine.py` and `gen_engine.py` build the AnswerSumm corpus and run the local models through Ollama. `gen_local.py` did the same for MS MARCO. `gen_claude_api.py` writes `corpus/claude_api/` through the Anthropic API: without `--run` it only prints the number of calls and the estimated cost, and it reads the key from `ANTHROPIC_API_KEY`. The `build_*_wf.py` and `ingest_*_wf.py` pairs produce the Claude notes and the fidelity verdicts. You don't need any of it to reproduce the analysis, since the corpus is committed.

## Earlier stages

`analysis_answersumm*.py`, `analysis_quartet.py`, `analysis_selfrecall.py`, `analysis_size.py`, `stylometry.py`, `matrix_full.py`, `retrieval*.py`, `pilot_retrieval.py` and `assemble.py` came before `analyze.py`. They're kept because the decision log refers to them.
