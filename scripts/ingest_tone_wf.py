"""Append the answersumm-tones workflow return to the #1 corpus (idempotent, append-only).

  python scripts/ingest_tone_wf.py <return.json>
<return.json> = the Workflow return value {haiku:[{fid, <tone>_note, <tone>_recall, ...}], sonnet:[...]}.
Writes rows {fact_id, author, model_id, condition, text} to corpus/answersumm/local_notes.jsonl and
local_recall.jsonl with condition in {formal,casual,terse,franglais}. Skips (fid,author,condition)
already present, so re-running is safe (never double-writes a relevant result).
"""
import json, os, sys
ROOT = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\answersumm"
TONES = ["formal", "casual", "terse", "franglais"]
data = json.load(open(sys.argv[1], encoding="utf-8"))
notes_p, rec_p = os.path.join(ROOT, "local_notes.jsonl"), os.path.join(ROOT, "local_recall.jsonl")
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
have_n = {(r["fact_id"], r["author"], r["condition"]) for r in jl(notes_p)}
have_r = {(r["fact_id"], r["author"], r["condition"]) for r in jl(rec_p)}
nrows, rrows = [], []
for model, items in data.items():
    for it in items:
        fid = it["fid"]
        for tone in TONES:
            note, rec = (it.get(f"{tone}_note") or "").strip(), (it.get(f"{tone}_recall") or "").strip()
            if note and (fid, model, tone) not in have_n:
                nrows.append({"fact_id": fid, "author": model, "model_id": model, "condition": tone, "text": note})
            if rec and (fid, model, tone) not in have_r:
                rrows.append({"fact_id": fid, "author": model, "model_id": model, "condition": tone, "text": rec})
with open(notes_p, "a", encoding="utf-8") as f:
    for r in nrows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(rec_p, "a", encoding="utf-8") as f:
    for r in rrows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"appended {len(nrows)} notes, {len(rrows)} recall queries (skipped {sum(len(v) for v in data.values())*len(TONES)-len(nrows)} existing notes)")
