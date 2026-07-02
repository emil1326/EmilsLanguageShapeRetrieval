# corpus/

The content-fixed dataset — **tracked in git on purpose** (it's the study's data artifact, not build output; see [`../docs/decisions/0001-architecture-and-recentering.md`](../docs/decisions/0001-architecture-and-recentering.md)).

Planned contents (`pilot/skeletons.jsonl` already drafted):

- `skeletons.jsonl` — the **K ≈ 500** neutral fact skeletons (`fact_id`, `cluster`, `fact`, `detail` — no style). **Derived from the sibling repo's vault** (`EmilsRecallIndexModelTest/corpus/vault/`) by stripping real notes to neutral form. The content held fixed.
- `notes.jsonl` — every author's natural-voice note per skeleton, with provenance (`fact_id`, `author_model`, `kind: note`, gen setup).
- `queries.jsonl` — every author's natural-voice recall query per skeleton (`kind: query`), plus the **two human query rows** (`human-recall` terse, `human-prompt` full prompt-as-query — Emil's real voice).
- `distractors.jsonl` — the fixed distractor pool (hardness calibrated in Phase 2; likely unused vault notes, which are semantically adjacent), held constant across all cells.
- `fidelity.jsonl` — per-item content-fidelity verdicts (blinded Fable-5 judge) + the drop record.
- `pilot/` — the Phase 1–2 mini corpus (12 vault-derived skeletons) used to de-risk the pivot and calibrate distractors.

Every row is stamped with enough provenance to trace it back to a skeleton and an author. Facts are neutral skeletons stripped from Emil's own notes; no raw private note text ships here (the sibling vault it derives from is separately Emil's).
