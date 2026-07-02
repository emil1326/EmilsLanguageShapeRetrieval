# corpus/

The content-fixed dataset — **tracked in git on purpose** (it's the study's data artifact, not build output; see [`../docs/decisions/0001-architecture-and-recentering.md`](../docs/decisions/0001-architecture-and-recentering.md)).

Empty until Phase 1. Planned contents:

- `skeletons.jsonl` — the K neutral fact skeletons (entities + relation + detail, no style). The content held fixed.
- `notes.jsonl` — every author's natural-voice note per skeleton, with provenance (`fact_id`, `author_model`, `kind: note`, gen params).
- `queries.jsonl` — every author's natural-voice recall query per skeleton (`kind: query`), plus the human query row.
- `distractors.jsonl` — the fixed distractor pool (hardness calibrated in Phase 2), held constant across all cells.
- `fidelity.jsonl` — per-item content-fidelity verdicts (non-author judge) + the drop record.
- `pilot/` — the Phase 1–2 mini corpus used to de-risk the pivot and calibrate distractors.

Every row is stamped with enough provenance to trace it back to a skeleton and an author. No private memory data — all facts are neutral synthetic skeletons.
