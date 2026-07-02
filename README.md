# EmilsLanguageShapeRetrieval

**Does a language model retrieve its own writing better than it retrieves anyone else's — holding the content and the retriever fixed — and if so, what is that advantage actually made of?**

[![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)](LICENSE)
![data: 100% synthetic](https://img.shields.io/badge/data-100%25%20synthetic-green.svg)
![status: design preregistered, pre-data](https://img.shields.io/badge/status-preregistered%20%C2%B7%20pre--data-orange.svg)

A self-contained, reproducible experiment. The retriever is a fixed third-party embedder (`e5-small`), never an LLM; the content is held fixed across authors; only *who phrased it* changes. A negative result is a valid result here — the numbers decide. Nothing in this repo is a result yet.

📄 **Writeup & verdict → [`paper/PAPER.md`](paper/PAPER.md)**  ·  🧪 **Brief → [`docs/brief.md`](docs/brief.md)**  ·  🗺️ **Build plan → [`docs/roadmap.md`](docs/roadmap.md)**

---

## Where this came from

This started from one observation, not a theory. When Claude (Opus) writes notes into a memory system and then Opus later queries that memory to pull them back, retrieval works noticeably better than when a *different* model asks for the same thing. Same stored notes, same retriever, only the asker changes — and the asker that also wrote the notes wins. The numbers that kicked it off were tiny, all one model family, so suggestive at best: a note queried by its own author hit the top far more often than the same note queried by another model, and a human asking for it did worst of all.

That could mean something real. Maybe every model has a **shape of language** — a characteristic way of phrasing an idea, its word choices, rhythm, structure, how terse or elaborated it runs — and a note and a query that share a shape land closer in the retriever's space than their meaning alone would justify. Or it could be an illusion of small numbers and a single family. This repo exists to tell which, and if it's real, to look at the shape and see what it's made of.

## The three roles (keep them apart — it's the whole game)

| Role | What it is |
|------|-----------|
| **note-author** | the model that *wrote* the stored memory |
| **query-author** | the model (or human) that phrases the recall *query* |
| **retriever** | the embedder that matches query to note — a fixed, third-party `e5-small`, **not** an LLM, unchanged across the study |

The claim under test, in one line: *holding content and retriever fixed, retrieval succeeds more when note-author and query-author share a shape, and degrades as their shapes diverge — worst at the tightest ranks (top-1).* The **diagonal** — the same model on both sides — is the star.

## The one pivot everything rests on

If each model invents its own facts, "shape" and "content" move together and every number is meaningless. So content is **held fixed**: we define neutral fact *skeletons* (entities + relation + key detail, terse, in no model's style), and each author rewrites the *same* skeleton into a note and a recall query in its own natural voice. Same content, N phrasings. That is the only thing that makes any measurement here mean anything. See [`docs/concept.md`](docs/concept.md).

## What we're actually going to find out

1. **Is the self-retrieval advantage real, or an illusion?** Controlled content, cross-family, honest statistics.
2. **If real, what is it made of?** Strip and normalize surface features one at a time (punctuation, sentence length, paraphrase) and watch which ones shrink the advantage. Whatever kills it names the shape.
3. **Is it shape, or the same mind picking the same facet?** A model may win on its own notes not for surface *shape* but because it re-selects the same salient angle when it writes and when it asks. There's a dedicated test to separate the two.
4. **How much does model migration cost a persistent memory?** If old notes stay shaped like a retired model while new queries arrive in a new shape, do the old memories retrieve worse. The practical stakes.

## Layout

| Path | What's in it |
|------|--------------|
| [`paper/PAPER.md`](paper/PAPER.md) | The living write-up. Everything explained for a curious reader. |
| [`docs/brief.md`](docs/brief.md) | The original brief. The north star; kept intact. |
| [`docs/roadmap.md`](docs/roadmap.md) | The build in phases, each a small experiment with a go/no-go gate. |
| [`docs/concept.md`](docs/concept.md) | Plain-language explainer + glossary. |
| [`docs/decisions/`](docs/decisions/) | The decision log — why the design is shaped this way. |
| [`design/`](design/) | The *frozen* study contract: preregistration, hypotheses, metrics. |
| `corpus/` | The content-fixed corpus once built: skeletons, notes, queries, provenance. Versioned on purpose. |
| `scripts/` | The pipeline: generation, retrieval matrix, stylometry, analysis. |
| `results/` | Metrics, heatmaps, shape cards. |

## Stack

Python 3.10+ · [`uv`](https://docs.astral.sh/uv/) · `e5-small` via `sentence-transformers` as the retriever (fixed) · AMD GPU via DirectML where a GPU helps.

**Authors** are Claude models generated on Emil's Claude subscription (no API key) — current tiers (`opus`/`sonnet`/`haiku`/`fable`) via subagents, and specific/older versions (the Opus 4.5→4.8 ladder, Sonnet 4.6→5) via a session `/model` switch. Local models via [Ollama](https://ollama.com) (`qwen3.5:4b/9b`, `llama3.2:3b`, `gemma4:e2b`) are the cross-family contrast; a human is the far anchor. The **diagonal** — a model retrieving its own writing — is the headline; the fine version gradient is a secondary, likely-low-signal arm. Full roster and rationale in [`design/preregistration.md`](design/preregistration.md).

The corpus is committed rather than regenerated every run — neither Ollama nor subscription generation is bit-for-bit deterministic, so the *artifact* is the source of truth and code regenerates it only on request.

## License

CC BY-NC 4.0 — see [`LICENSE`](LICENSE). Facts are neutral synthetic skeletons; no private memory data ships in this repo.
