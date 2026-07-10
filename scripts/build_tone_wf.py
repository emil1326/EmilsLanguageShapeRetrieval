"""Generate a LEAN Claude workflow that writes #1 (AnswerSumm) TONE arms for haiku+sonnet, so
M6 (tone alignment) / M7 (within-Claude) reach full parity with #0. Registers are byte-identical
to #0 (gen_local.py STYLES), applied to the SUMMARIZATION task (summarize the source in register X).

  python scripts/build_tone_wf.py <start> <count> <outpath>
Emits a workflow embedding sources[start:start+count]; each agent (per source, per model) returns
4 tone notes + 4 own-note recall queries (8 fields). haiku then sonnet => 2*count agents.
Run via Workflow({scriptPath}); the return is {haiku:[...], sonnet:[...]} -> append via ingest_tone_wf.py.
"""
import json, sys, re
start, count, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ROOT = "corpus/answersumm"
_ctrl = re.compile(r"[\x00-\x1f\x7f]+")
def clean(t): return _ctrl.sub(" ", t).strip()
src = {json.loads(l)["fact_id"]: json.loads(l) for l in open(ROOT+"/sources.jsonl", encoding="utf-8")}
fids = [f"as{i:04d}" for i in range(start, start+count) if f"as{i:04d}" in src]
items = [{"fid": f, "source": clean(src[f]["source_text"])} for f in fids]
ITEMS_JS = json.dumps(items, ensure_ascii=False)

TEMPLATE = r'''export const meta = { name: 'answersumm-tones', description: '#1 tone arms (formal/casual/terse/franglais) for haiku+sonnet, summarization', phases: [{ title: 'haiku' }, { title: 'sonnet' }] }
const ITEMS = %(items)s
const MODELS = ['haiku','sonnet']
const SCHEMA = {"type":"object","additionalProperties":false,
  "required":["formal_note","casual_note","terse_note","franglais_note","formal_recall","casual_recall","terse_recall","franglais_recall"],
  "properties":{"formal_note":{"type":"string"},"casual_note":{"type":"string"},"terse_note":{"type":"string"},"franglais_note":{"type":"string"},
  "formal_recall":{"type":"string"},"casual_recall":{"type":"string"},"terse_recall":{"type":"string"},"franglais_recall":{"type":"string"}}}
const P = (it, model) => `You are the ${model} language model writing a memory note. Read the SOURCE (a StackExchange answer thread) and summarize it into ONE concise note of ~50 words (2-4 sentences) capturing the key facts — FOUR times, once in each register below. Keep the SAME facts every time; only the register (voice) changes.

SOURCE:
${it.source}

Write eight fields:
- formal_note: summarize in a formal, academic register: full sentences, precise, no contractions, no slang.
- casual_note: summarize super casually, like a text to a friend: contractions, lowercase ok, filler words, loose.
- terse_note: summarize in terse note form: fragments, keywords, minimal words, no filler.
- franglais_note: summarize in Quebec franglais: English mixed with casual French words and expressions, informal.
- formal_recall / casual_recall / terse_recall / franglais_recall: for EACH note, one short realistic search query you would fire later to find THAT note again (derive it from the note, not the source; a query, not a summary).`
const out = {}
for (const model of MODELS) {
  phase(model)
  const rows = await parallel(ITEMS.map(it => () =>
    agent(P(it, model), { model, schema: SCHEMA, effort: 'low', label: `${model}:${it.fid}`, phase: model })
      .then(r => (r ? { fid: it.fid, ...r } : null))))
  out[model] = rows.filter(Boolean)
  log(`${model}: ${out[model].length}/${ITEMS.length} tone-sets`)
}
return out
'''
js = (TEMPLATE % {"items": ITEMS_JS}).replace("\r", "").replace("\t", "  ")
open(outp, "w", encoding="utf-8", newline="\n").write(js)
print(f"wrote {outp}: {len(items)} sources ({fids[0]}..{fids[-1]}), 2x{len(items)} agents, chars={len(js)}")
