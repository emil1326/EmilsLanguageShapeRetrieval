"""Generate a LEAN Claude workflow script (data embedded by code, disk->disk, off the
orchestrator's token budget). Minimal agents: no agentType, source in the prompt, effort=low
=> non-thinking string->string, ~1-2k tokens/agent (vs ~24k for general-purpose+grep).

  python scripts/build_claude_wf.py <model> <start> <count> <outpath>
Writes a workflow .js embedding sources[start:start+count]; invoke via Workflow({scriptPath}).
"""
import json, sys, re
model, start, count, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ROOT = "corpus/answersumm"
_ctrl = re.compile(r"[\x00-\x1f\x7f]+")
def clean(t): return _ctrl.sub(" ", t).strip()      # strip control chars (approval dialog rejects them)
src = {json.loads(l)["fact_id"]: json.loads(l) for l in open(ROOT+"/sources.jsonl", encoding="utf-8")}
kp  = {json.loads(l)["fact_id"]: json.loads(l)["key_points"] for l in open(ROOT+"/keypoints.jsonl", encoding="utf-8")}
fids = [f"as{i:04d}" for i in range(start, start+count) if f"as{i:04d}" in src]
items = [{"fid": f, "source": clean(src[f]["source_text"]), "kp": clean(kp.get(f, ""))} for f in fids]
ITEMS_JS = json.dumps(items, ensure_ascii=False)

TEMPLATE = r'''export const meta = { name: 'claude-lean-%(model)s', description: 'lean %(model)s AnswerSumm notes (minimal agent, effort low)', phases: [{ title: '%(model)s' }] }
const ITEMS = %(items)s
const SCHEMA = {"type":"object","additionalProperties":false,"required":["free_note","ctrl_note","recall_free","recall_ctrl"],"properties":{"free_note":{"type":"string"},"ctrl_note":{"type":"string"},"recall_free":{"type":"string"},"recall_ctrl":{"type":"string"}}}
const P = (it) => `You are the %(model)s language model writing a note into your own memory, in YOUR OWN natural voice. Keep each field concise: ~50 words, 2-4 sentences.

SOURCE (a StackExchange answer thread):
${it.source}

KEY POINTS (a terse list of the same content):
${it.kp}

Write four fields:
- free_note: summarize the SOURCE in your voice (key facts, drop the rest).
- ctrl_note: write up ALL the KEY POINTS in your voice.
- recall_free: one short realistic search query you would fire later to find free_note again (derive it from the note, not the source; a query, not a summary).
- recall_ctrl: same, to find ctrl_note.`
phase('%(model)s')
const rows = await parallel(ITEMS.map(it => () =>
  agent(P(it), { model: '%(model)s', schema: SCHEMA, effort: 'low', label: `%(model)s:${it.fid}`, phase: '%(model)s' })
    .then(r => (r ? { fid: it.fid, ...r } : null))))
const done = rows.filter(Boolean)
log(`%(model)s: ${done.length}/${ITEMS.length} notes`)
return { model: '%(model)s', notes: done }
'''
js = (TEMPLATE % {"model": model, "items": ITEMS_JS}).replace("\r", "").replace("\t", "  ")
open(outp, "w", encoding="utf-8", newline="\n").write(js)
print(f"wrote {outp}: {len(items)} items ({fids[0]}..{fids[-1]}), script chars={len(js)}")
