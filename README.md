# EmilsLanguageShapeRetrieval

**Does a language model find its own notes better than the same notes written by someone else? And if so, what is that advantage actually made of?**

[![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)](LICENSE)
![data: MS MARCO + AnswerSumm](https://img.shields.io/badge/data-MS%20MARCO%20%2B%20AnswerSumm-green.svg)
![status: results in](https://img.shields.io/badge/status-results%20in%20%C2%B7%20v2.0-brightgreen.svg)

The retriever is a fixed third-party embedder, never an LLM. The content is held fixed across authors, and only *who phrased it* changes. A negative result is a valid result here, the numbers decide.

📄 **The paper → [`paper/PAPER_final.md`](paper/PAPER_final.md)**  ·  🔁 **Second embedder + stats → [`results/robustness.md`](results/robustness.md)**  ·  🧪 **Original brief → [`docs/brief.md`](docs/brief.md)**

---

## The short version

Yeah, models do find their own notes more easily, and by a LOT when the notes are real summaries. But it's mostly just shared words. A plain keyword index (BM25) sees the same jump.

Here's the main table: three local models, each one looking for its own note among three that say the same thing, so pure luck is 0.333. The residual is what the embedder finds *on top of* word overlap.

| | e5 | nomic | BM25 | e5 residual | nomic residual |
|---|---:|---:|---:|---:|---:|
| Paraphrases (1 to 2× compression) | 0.498 | 0.493 | 0.436 | **+0.062** | **+0.058** |
| Summaries, free | 0.751 | 0.780 | 0.707 | +0.044 | **+0.073** |
| Summaries, same key points for everyone | 0.736 | 0.744 | 0.707 | +0.029 | +0.038 |

*Bold = the 95% interval excludes zero.*

So there's a small "voice" signal left over, it depends on the model (Qwen and Llama mostly), and it doesn't measurably grow when the notes get more compressed. Writing in the same register, or being human, helps the keyword index more than it helps the embedders.

The second embedder was worth it, honestly. With e5 alone I'd have told you the signal vanishes in summaries. nomic doesn't agree.

I also wondered if Claude Code itself was making the Claude models sound alike, so I redid their notes straight through the API ([`harness_control.md`](results/harness_control.md)), then again with Opus 5.5, Sonnet 5.5 and Haiku 5.5 ([`newer_models.md`](results/newer_models.md)). Same story both times: pooled together, there's nothing measurable left once you take out the shared words.

## Where this came from

This started from one observation, not a theory. When Claude (Opus) writes notes into a memory system and then Opus later queries that memory to pull them back, retrieval works noticeably better than when a *different* model asks for the same thing. Same stored notes, same retriever, only the asker changes — and the asker that also wrote the notes wins. The numbers that kicked it off were tiny, all one model family, so suggestive at best: a note queried by its own author hit the top far more often than the same note queried by another model, and a human asking for it did worst of all.

That could mean something real. Maybe every model has a **shape of language** — a characteristic way of phrasing an idea, its word choices, rhythm, structure, how terse or elaborated it runs — and a note and a query that share a shape land closer in the retriever's space than their meaning alone would justify. Or it could be an illusion of small numbers and a single family. This repo exists to tell which. (Spoiler: a bit of both, as you saw above.)

## The three roles (keep them apart — it's the whole game)

| Role | What it is |
|------|-----------|
| **note-author** | the model that *wrote* the stored memory |
| **query-author** | the model (or human) that phrases the recall *query* |
| **retriever** | the embedder that matches query to note — a fixed third-party embedder (`e5-small`, then `nomic-embed-text` as a double check), **not** an LLM |

The claim under test, in one line: *with the content and the retriever held fixed, a query finds a note more easily when both come from the same author, and by more than the words they share.*

## The one pivot everything rests on

If each model picks its own facts, "shape" and "content" move together and every number is meaningless. So for each fact, every author writes the *same content*, and each author's query has to pick its own note out of that group. Same content, N phrasings. That's the only thing that makes any measurement here mean anything.

It runs on two public datasets, 150 facts each: rewriting short MS MARCO passages, and summarizing long AnswerSumm threads from 28 StackExchange communities. The authors are three Claude tiers (Opus, Sonnet, Haiku), three small local models (Llama 3.2 3B, Qwen 3.5 4B, Gemma 4 e2b), a Qwen 2.5 ladder from 0.5B to 14B, and the human text that comes with each dataset.

## What's still open

The migration question (do old notes get harder to find when you swap the model that wrote them?) is the one I care about most, and it still hasn't been run. Same for stripping surface features one by one to see what the signal is made of. Opus' summaries were never checked for fidelity either. The full list is in the paper, section 6.

## Run it

The notes, queries and judgments are all committed, so you can redo the analysis without generating anything. The only thing missing is the 150 MS MARCO passages: the repo just has their IDs, and `fetch_msmarco.py` downloads them (about 21 MB) and checks each one.

```powershell
pip install -r requirements.txt
```

```powershell
python scripts/fetch_msmarco.py
```

```powershell
python scripts/analyze.py msmarco
```

```powershell
python scripts/analyze.py answersumm
```

```powershell
python scripts/robustness.py
```

The last one needs [Ollama](https://ollama.com) running with `nomic-embed-text` pulled. The repo path and the e5 cache path are hardcoded at the top of `scripts/englib.py`, so change those first. It also runs Hugging Face in offline mode by default: set `HF_HUB_OFFLINE=0` and `TRANSFORMERS_OFFLINE=0` the first time so it can download e5.

## Layout

| Path | What's in it |
|------|--------------|
| [`paper/PAPER_final.md`](paper/PAPER_final.md) | The paper. Start here. |
| `paper/PAPER.md`, `PAPER_clean.md`, `PAPER_bare.md` | The three earlier drafts, kept as they were. Some of their claims are corrected in the final one (Appendix B). [`paper/README.md`](paper/README.md) says what changed around them, commit hashes included. |
| `results/` | The metric ledgers, the cross-dataset relation, the robustness pass. The HTML reports match the old drafts. |
| `corpus/` | Sources, notes and queries. `public/` is MS MARCO, `answersumm/` is AnswerSumm. |
| `scripts/` | Generation and analysis. |
| [`docs/`](docs/README.md) | The original brief, concept and roadmap, all from before the data. |
| [`docs/decisions/`](docs/decisions/) | The decision log and the three audits, including everything that turned out to be wrong. |
| [`design/`](design/) | The original preregistration draft. The study moved away from it, the paper says how. |

## License

The code, the paper and the generated notes are CC BY-NC 4.0, see [`LICENSE`](LICENSE). The source texts aren't mine and keep their own terms: MS MARCO is for non-commercial research only, and AnswerSumm is CC BY-SA 4.0. Details in [`corpus/README.md`](corpus/README.md).
