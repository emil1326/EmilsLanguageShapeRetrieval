"""Lean Fable-5 fidelity workflow for #1 (M1). Closes the audit gap: §6.1 claimed local fidelity
was "comparably high" but it was never run. Blinded judge (Fable, NOT an author) scores each note
against its source for faithfulness (covers the key facts, adds no hallucination).

  python scripts/build_fidelity_wf.py <start> <count> <outpath>
One agent per source judges the FREE-arm notes of the 5 main authors, presented as anonymized
slots (note_1..note_5) so the judge is blind to author identity. Author order is fixed and mapped
back on ingest. Return: {fid, verdicts:[{faithful,issue}]} per source. Ingest via ingest_fidelity_wf.py.
"""
import json, sys, re
start, count, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ROOT = "corpus/answersumm"
AUTHORS = ["llama3.2:3b", "qwen3.5:4b", "gemma4:e2b", "haiku", "sonnet"]   # fixed slot order
_ctrl = re.compile(r"[\x00-\x1f\x7f]+")
def clean(t): return _ctrl.sub(" ", t or "").strip()
src = {json.loads(l)["fact_id"]: json.loads(l)["source_text"] for l in open(ROOT+"/sources.jsonl", encoding="utf-8")}
NOTE = {}
for l in open(ROOT+"/local_notes.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("condition") == "free": NOTE.setdefault(r["fact_id"], {})[r["author"]] = r["text"]
fids = [f"as{i:04d}" for i in range(start, start+count) if f"as{i:04d}" in src and all(a in NOTE.get(f"as{i:04d}", {}) for a in AUTHORS)]
items = [{"fid": f, "source": clean(src[f]), "notes": [clean(NOTE[f][a]) for a in AUTHORS]} for f in fids]
ITEMS_JS = json.dumps(items, ensure_ascii=False)

TEMPLATE = r'''export const meta = { name: 'answersumm-fidelity', description: 'Fable-5 blinded fidelity of #1 free-arm notes vs source (M1)', phases: [{ title: 'judge' }] }
const ITEMS = %(items)s
const SCHEMA = {"type":"object","additionalProperties":false,"required":["verdicts"],"properties":{"verdicts":{"type":"array","minItems":5,"maxItems":5,"items":{"type":"object","additionalProperties":false,"required":["faithful","issue"],"properties":{"faithful":{"type":"boolean"},"issue":{"type":"string"}}}}}}
const P = (it) => `You are a careful, impartial fidelity judge. Below is a SOURCE document and FIVE short notes that each claim to summarize it. For EACH note, decide whether it is FAITHFUL to the source: it must capture the source's key facts without adding anything not supported by the source (no hallucination) and without a materially misleading omission. Minor compression is fine; a note is UNfaithful only if it invents facts or badly distorts/omits the main point.

SOURCE:
${it.source}

NOTES:
${it.notes.map((n,i)=>`note_${i+1}: ${n}`).join('\n\n')}

Return "verdicts": an array of exactly 5 objects in note order (note_1..note_5), each {faithful: true|false, issue: "" if faithful else a short reason}.`
phase('judge')
const rows = await parallel(ITEMS.map(it => () =>
  agent(P(it), { model: 'fable', schema: SCHEMA, effort: 'low', label: `fidelity:${it.fid}`, phase: 'judge' })
    .then(r => (r ? { fid: it.fid, verdicts: r.verdicts } : null))))
const done = rows.filter(Boolean)
log(`fidelity: ${done.length}/${ITEMS.length} judged`)
return { authors: %(authors)s, results: done }
'''
js = (TEMPLATE % {"items": ITEMS_JS, "authors": json.dumps(AUTHORS)}).replace("\r", "").replace("\t", "  ")
open(outp, "w", encoding="utf-8", newline="\n").write(js)
print(f"wrote {outp}: {len(items)} sources ({fids[0]}..{fids[-1]}), {len(items)} agents, chars={len(js)}")
