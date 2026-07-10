"""Generate a combined Claude workflow that writes ALL of opus's #1 arms in one pass per source —
free + ctrl notes, the 4 tone registers, and a recall query for each (12 fields). Brings opus to
full parity with haiku/sonnet on #1. Registers byte-identical to #0 (gen_local.py STYLES).

  python scripts/build_opus_wf.py <start> <count> <outpath>
Embeds sources[start:start+count] + their key-points; each agent (opus) returns 12 fields.
Run via Workflow({scriptPath}); return {notes:[{fid, ...12}]} -> ingest_opus_wf.py.
"""
import json, sys, re
start, count, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ROOT = "corpus/answersumm"
_ctrl = re.compile(r"[\x00-\x1f\x7f]+")
def clean(t): return _ctrl.sub(" ", t or "").strip()
src = {json.loads(l)["fact_id"]: json.loads(l) for l in open(ROOT+"/sources.jsonl", encoding="utf-8")}
kp  = {json.loads(l)["fact_id"]: json.loads(l)["key_points"] for l in open(ROOT+"/keypoints.jsonl", encoding="utf-8")}
fids = [f"as{i:04d}" for i in range(start, start+count) if f"as{i:04d}" in src and f"as{i:04d}" in kp]
items = [{"fid": f, "source": clean(src[f]["source_text"]), "kp": clean(kp[f])} for f in fids]
ITEMS_JS = json.dumps(items, ensure_ascii=False)

TEMPLATE = r'''export const meta = { name: 'answersumm-opus', description: 'opus #1 full parity: free/ctrl + 4 tone registers + recalls', phases: [{ title: 'opus' }] }
const ITEMS = %(items)s
const F = ["free_note","ctrl_note","formal_note","casual_note","terse_note","franglais_note","recall_free","recall_ctrl","recall_formal","recall_casual","recall_terse","recall_franglais"]
const SCHEMA = {"type":"object","additionalProperties":false,"required":F,"properties":Object.fromEntries(F.map(k=>[k,{"type":"string"}]))}
const P = (it) => `You are the opus language model writing notes into your own memory, in your natural voice unless a register is specified. Read the SOURCE (a StackExchange answer thread) and the KEY POINTS (a terse list of the same content). Produce SIX ~50-word notes (2-4 sentences each) capturing the key facts, then one short realistic recall search query per note (derived from THAT note, not the source; a query, not a summary).

SOURCE:
${it.source}

KEY POINTS:
${it.kp}

Notes:
- free_note: summarize the SOURCE in your own natural voice (keep the key facts, drop the rest).
- ctrl_note: write up ALL the KEY POINTS in your own voice.
- formal_note: summarize the SOURCE in a formal, academic register: full sentences, precise, no contractions, no slang.
- casual_note: summarize super casually, like a text to a friend: contractions, lowercase ok, filler words, loose.
- terse_note: summarize in terse note form: fragments, keywords, minimal words, no filler.
- franglais_note: summarize in Quebec franglais: English mixed with casual French words and expressions, informal.
Recalls (one per note): recall_free, recall_ctrl, recall_formal, recall_casual, recall_terse, recall_franglais.`
phase('opus')
const rows = await parallel(ITEMS.map(it => () =>
  agent(P(it), { model: 'opus', schema: SCHEMA, effort: 'low', label: `opus:${it.fid}`, phase: 'opus' })
    .then(r => (r ? { fid: it.fid, ...r } : null))))
const done = rows.filter(Boolean)
log(`opus: ${done.length}/${ITEMS.length}`)
return { model: 'opus', notes: done }
'''
js = (TEMPLATE % {"items": ITEMS_JS}).replace("\r", "").replace("\t", "  ")
open(outp, "w", encoding="utf-8", newline="\n").write(js)
print(f"wrote {outp}: {len(items)} sources ({fids[0]}..{fids[-1]}), {len(items)} agents, chars={len(js)}")
