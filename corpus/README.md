# corpus/

The data behind the paper, tracked in git on purpose. Generation isn't deterministic, so these files are the reference and the analysis reproduces from them.

## The two datasets in the paper

| Folder | Task | Facts | Source |
|---|---|---:|---|
| `public/` | #0, paraphrase | 150 | [MS MARCO v1.1](https://microsoft.github.io/msmarco/) |
| `answersumm/` | #1, summarization | 150 | [AnswerSumm](https://huggingface.co/datasets/alexfabbri/answersumm), 28 StackExchange communities |

Main files:

- `passages.jsonl`, `sources.jsonl`: the source text, the real question and the human note. For #0, `passages.jsonl` isn't in the repo: `passages.ids.jsonl` says where each passage is in MS MARCO, and `python scripts/fetch_msmarco.py` rebuilds the file and checks every hash.
- `notes.jsonl`, `local_notes.jsonl`: one note per author, fact and `condition`. On #0 the Claude notes are in `notes.jsonl`. On #1 every author is in `local_notes.jsonl`.
- `claude_recall.jsonl`, `local_recall.jsonl`: each author's recall query, written from its own note.
- `queries.jsonl`, `local_queries.jsonl` (#0 only): queries written from the source instead.
- `keypoints.jsonl` (#1 only): the shared key points used by the `ctrl` arm.
- `distractors.jsonl`, `hard_negatives.jsonl` (#0 only): pools from an earlier test that the paper no longer uses. Not in the repo either: `python scripts/fetch_msmarco.py --pools` rebuilds them (about 217 MB to download).

`claude_api/` holds Claude notes and recall queries for both datasets, generated straight through the Anthropic API with no system prompt. It has the three models of the study plus Opus 5.5, Sonnet 5.5, Haiku 5.5 and Fable 5.2. `manifest.json` has the exact model IDs, settings and cost. They're a control: the main results use the files above.

`condition` is the arm (`default`, `free`, `ctrl`) or the register (`formal`, `casual`, `terse`, `franglais`). Notes are only ever appended. Rosters are pinned in `scripts/analyze.py`.

## Earlier material

The files at the root of this folder and in `pilot/` come from the first design, which used neutral fact skeletons. The paper doesn't use them.

## Third-party terms

The source texts are not covered by this repository's license.

- **MS MARCO**: Microsoft provides it for non-commercial research purposes only, without extending any license, and notes that it may not own the rights in the documents. None of its passages are shipped here, only their identifiers. The notes in `public/` are rewrites of those passages, and some stay close to the original wording. Read the [terms](https://microsoft.github.io/msmarco/) before reusing `public/`.
- **AnswerSumm**: CC BY-SA 4.0 according to its [dataset card](https://huggingface.co/datasets/alexfabbri/answersumm), built from a StackExchange data dump. The sources, questions and reference summaries in `answersumm/` stay under those terms. Credit: Fabbri et al., 2021, [arXiv:2111.06474](https://arxiv.org/abs/2111.06474).
