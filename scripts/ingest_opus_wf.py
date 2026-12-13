"""Ingest the answersumm-opus workflow return(s) into the #1 corpus (idempotent, append-only).

  python scripts/ingest_opus_wf.py <return1.json> [<return2.json> ...]
Each return = {model:'opus', notes:[{fid, free_note, ctrl_note, <tone>_note, recall_free, ...}]}.
Writes {fact_id, author:'opus', model_id:'opus', condition, text} rows to local_notes.jsonl and
local_recall.jsonl for condition in {free,ctrl,formal,casual,terse,franglais}. Skips existing.
"""
import json, os, sys
ROOT = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\answersumm"
CONDS = ["free", "ctrl", "formal", "casual", "terse", "franglais"]
notes_p, rec_p = os.path.join(ROOT, "local_notes.jsonl"), os.path.join(ROOT, "local_recall.jsonl")
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
have_n = {(r["fact_id"], r["author"], r["condition"]) for r in jl(notes_p)}
have_r = {(r["fact_id"], r["author"], r["condition"]) for r in jl(rec_p)}
nrows, rrows = [], []
for path in sys.argv[1:]:
    d = json.load(open(path, encoding="utf-8"))
    for it in d.get("notes", []):
        fid = it["fid"]
        for c in CONDS:
            note = (it.get(f"{c}_note") or "").strip()
            rec = (it.get(f"recall_{c}") or "").strip()
            if note and (fid, "opus", c) not in have_n:
                nrows.append({"fact_id": fid, "author": "opus", "model_id": "opus", "condition": c, "text": note})
            if rec and (fid, "opus", c) not in have_r:
                rrows.append({"fact_id": fid, "author": "opus", "model_id": "opus", "condition": c, "text": rec})
with open(notes_p, "a", encoding="utf-8") as f:
    for r in nrows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(rec_p, "a", encoding="utf-8") as f:
    for r in rrows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"appended {len(nrows)} opus notes, {len(rrows)} opus recall queries")
