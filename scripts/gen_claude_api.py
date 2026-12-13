"""Harness control: regenerate the natural-voice Claude notes through the Anthropic API, no system prompt.

  python scripts/gen_claude_api.py                  # dry run: number of calls and estimated cost, sends nothing
  python scripts/gen_claude_api.py --run            # submits what is missing, waits, writes corpus/claude_api/

The committed Claude notes were written by Claude Code subagents, so each call also carried the Claude Code
system prompt, its tools and its skill list. Here the same model versions get the same user prompts with no
system prompt and no tools. Two things could not be kept identical:
  - #1, Haiku and Sonnet: the subagents fetched their source with grep. Here it is pasted in the prompt.
  - the answer comes back as structured output, where Claude Code used a StructuredOutput tool with the same schema.
Temperature cannot be set: every model here except Haiku 4.5 rejects the parameter. All run at the API default.

The newer models (Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.2) have no Claude Code version. Each one takes the prompt
and effort of the model it succeeds, so only the model changes. Fable takes the Sonnet and Haiku prompt.

The key is read from ANTHROPIC_API_KEY and is never written anywhere. Calls go through the Batch API (half price).
Nothing in corpus/public or corpus/answersumm is touched. Finished requests are kept in .cache/claude_api/, so a
second --run only sends what is missing.
"""
import datetime, hashlib, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import englib

OUT = os.path.join(englib.REPO, "corpus", "claude_api")
CACHE = os.path.join(englib.REPO, ".cache", "claude_api")
MODELS = {"opus": "claude-opus-4-8", "sonnet": "claude-sonnet-5", "haiku": "claude-haiku-4-5-20251001",
          "opus55": "claude-opus-5-5", "sonnet55": "claude-sonnet-5-5", "haiku55": "claude-haiku-5-5", "fable52": "claude-fable-5-2"}
TIER = lambda a: a.rstrip("0123456789")                                       # opus55 -> opus: the name used in the prompt
PRICE = {"opus": (5.0, 25.0), "sonnet": (2.0, 10.0), "haiku": (1.0, 5.0),     # $/MTok in, out; batch = half
         "opus55": (4.0, 20.0), "sonnet55": (2.0, 10.0), "haiku55": (0.10, 0.50), "fable52": (8.0, 40.0)}
MAX_USD = float(os.environ.get("MAX_USD", "120"))                              # total: already spent + this run
THINK_GUESS = {"notes0": 9000, "recall0": 5000, "as": 700}                    # thinking tokens per call, for the estimate

OBJ = lambda fields: {"type": "object", "additionalProperties": False, "required": list(fields), "properties": fields}
STR = {"type": "string"}
LIST = lambda key, field: OBJ({key: {"type": "array", "items": OBJ({"fact_id": STR, field: STR})}})
F4 = ["free_note", "ctrl_note", "recall_free", "recall_ctrl"]
F12 = ["free_note", "ctrl_note", "formal_note", "casual_note", "terse_note", "franglais_note",
       "recall_free", "recall_ctrl", "recall_formal", "recall_casual", "recall_terse", "recall_franglais"]

# ---------------------------------------------------------------- prompts (copied from the original workflows)
NOTES0 = """You are recording facts into a personal memory. For EACH passage below, rewrite it as a memory note in YOUR OWN natural voice and phrasing — but keep the CONTENT identical: the same facts, numbers, entities, and claims, adding NOTHING and dropping nothing. Same information, only your wording and framing. Usually 1-3 sentences. Do not answer a question or address a reader; just record the fact.

Return exactly one note per fact_id.

Passages (fact_id | passage):
"""
RECALL0 = """Below are notes YOU wrote earlier into your memory. Later you want to recall each one. For EACH, write ONE short, realistic search query you would fire to find THIS note again — a query, not a restatement, do not repeat the whole note. Return exactly one query per fact_id.

Your notes (fact_id | note):
"""
AS_SMALL = """You are the {m} model, writing notes into a personal memory. Work ONLY on item {fid}.

"source_text" (a long StackExchange answer thread):
{src}

"key_points" (a terse bullet list of the same content):
{kp}

Then write, in YOUR OWN natural voice — concise, ~50 words, 2-4 sentences each:
- free_note: a memory note summarizing "source_text" (keep the key facts, drop the rest, your phrasing).
- ctrl_note: a memory note that writes up ALL of "key_points" (cover them, your phrasing).
- recall_free: ONE short realistic search query you'd fire later to find free_note again — derive it from the note, a query not a summary.
- recall_ctrl: same, to find ctrl_note.

Return exactly those four fields as strings."""
AS_OPUS = """You are the opus language model writing notes into your own memory, in your natural voice unless a register is specified. Read the SOURCE (a StackExchange answer thread) and the KEY POINTS (a terse list of the same content). Produce SIX ~50-word notes (2-4 sentences each) capturing the key facts, then one short realistic recall search query per note (derived from THAT note, not the source; a query, not a summary).

SOURCE:
{src}

KEY POINTS:
{kp}

Notes:
- free_note: summarize the SOURCE in your own natural voice (keep the key facts, drop the rest).
- ctrl_note: write up ALL the KEY POINTS in your own voice.
- formal_note: summarize the SOURCE in a formal, academic register: full sentences, precise, no contractions, no slang.
- casual_note: summarize super casually, like a text to a friend: contractions, lowercase ok, filler words, loose.
- terse_note: summarize in terse note form: fragments, keywords, minimal words, no filler.
- franglais_note: summarize in Quebec franglais: English mixed with casual French words and expressions, informal.
Recalls (one per note): recall_free, recall_ctrl, recall_formal, recall_casual, recall_terse, recall_franglais."""

_ctrl = re.compile(r"[\x00-\x1f\x7f]+")
clean = lambda t: _ctrl.sub(" ", t or "").strip()


def params(author, prompt, schema, effort, max_tokens):
    """No system prompt, no tools. Haiku 4.5 has no effort setting and needs a thinking budget."""
    p = dict(model=MODELS[author], max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}],
             output_config={"format": {"type": "json_schema", "schema": schema}})
    if author == "haiku":
        p["thinking"] = {"type": "enabled", "budget_tokens": 8000}
    else:
        p["thinking"] = {"type": "adaptive"}; p["output_config"]["effort"] = effort
    return p


def stage_notes():
    """#0 notes (one call per model, all 150 passages, as in the original) and all of #1."""
    R = {}
    lines = "\n".join(f"{r['fact_id']} | {r['passage']}" for r in englib.load("msmarco", "passages.jsonl"))
    for a in MODELS:
        R[f"notes0-{a}"] = params(a, NOTES0 + lines, LIST("notes", "note"), "high", 64000)
    kp = {r["fact_id"]: clean(r["key_points"]) for r in englib.load("answersumm", "keypoints.jsonl")}
    for r in englib.load("answersumm", "sources.jsonl"):
        f, s = r["fact_id"], clean(r["source_text"])
        for a in MODELS:
            t = (AS_OPUS if TIER(a) == "opus" else AS_SMALL).replace("{m}", TIER(a)).replace("{fid}", f).replace("{kp}", kp[f]).replace("{src}", s)
            R[f"as-{a}-{f}"] = params(a, t, OBJ({k: STR for k in (F12 if TIER(a) == "opus" else F4)}), "low" if TIER(a) == "opus" else "high", 16000)
    return R


def stage_recall(done):
    """#0 recall queries, each model reading its own new notes."""
    R = {}
    for a in MODELS:
        notes = done.get(f"notes0-{a}")
        if notes:
            lines = "\n".join(f"{n['fact_id']} | {n['note']}" for n in notes["data"]["notes"])
            R[f"recall0-{a}"] = params(a, RECALL0 + lines, LIST("recall", "query"), "high", 64000)
    return R


# ---------------------------------------------------------------- batches
def load_done():
    return {r["id"]: r for r in englib.jl(os.path.join(CACHE, "done.jsonl"))}


def run_stage(client, reqs):
    todo = {k: v for k, v in reqs.items() if k not in load_done()}
    if not todo: return
    pend = os.path.join(CACHE, "pending.json")
    if os.path.exists(pend): bid = json.load(open(pend))["id"]; print("resuming", bid, flush=True)
    else:
        bid = client.messages.batches.create(requests=[{"custom_id": k, "params": v} for k, v in todo.items()]).id
        json.dump({"id": bid}, open(pend, "w")); print(f"submitted {len(todo)} requests: {bid}", flush=True)
    while (b := client.messages.batches.retrieve(bid)).processing_status != "ended": time.sleep(30)
    print("ended:", b.request_counts.model_dump(), flush=True)
    with open(os.path.join(CACHE, "done.jsonl"), "a", encoding="utf-8", newline="\n") as f:
        for r in client.messages.batches.results(bid):
            if r.result.type != "succeeded":
                print("  !", r.custom_id, r.result.type, getattr(getattr(r.result, "error", None), "error", "")); continue
            m = r.result.message; text = "".join(x.text for x in m.content if x.type == "text")
            try: data = json.loads(text) if m.stop_reason == "end_turn" else None
            except ValueError: data = None
            if data is None: print("  !", r.custom_id, "unusable answer, stop_reason", m.stop_reason); continue
            f.write(json.dumps({"id": r.custom_id, "model": m.model, "in": m.usage.input_tokens, "out": m.usage.output_tokens, "data": data}, ensure_ascii=False) + "\n")
    os.remove(pend)


def write_corpus(sent):
    done = load_done(); rows = {("msmarco", "notes"): [], ("msmarco", "recall"): [], ("answersumm", "notes"): [], ("answersumm", "recall"): []}
    valid = {r["fact_id"] for r in englib.load("msmarco", "passages.jsonl")}
    def add(ds, kind, f, a, cond, text):
        if (text or "").strip(): rows[(ds, kind)].append({"fact_id": f, "author": a, "model_id": done_model, "condition": cond, "text": text.strip()})
    for k, r in sorted(done.items()):
        stage, a = k.split("-")[:2]; done_model = r["model"]
        if stage == "notes0": [add("msmarco", "notes", n["fact_id"], a, "default", n["note"]) for n in r["data"]["notes"] if n["fact_id"] in valid]
        elif stage == "recall0": [add("msmarco", "recall", n["fact_id"], a, "default", n["query"]) for n in r["data"]["recall"] if n["fact_id"] in valid]
        else:
            f = k.split("-")[2]
            for c in ("free", "ctrl", "formal", "casual", "terse", "franglais"):
                add("answersumm", "notes", f, a, c, r["data"].get(c + "_note")); add("answersumm", "recall", f, a, c, r["data"].get("recall_" + c))
    os.makedirs(OUT, exist_ok=True)
    for (ds, kind), rs in rows.items():
        with open(os.path.join(OUT, f"{ds}_{kind}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"corpus/claude_api/{ds}_{kind}.jsonl: {len(rs)} rows")
    import anthropic
    groups = {}
    for k, p in sent.items():
        g = "-".join(k.split("-")[:2]); d = groups.setdefault(g, {"calls": 0, "answered": 0, "input_tokens": 0, "output_tokens": 0, "models_returned": set()})
        d.update(model=p["model"], max_tokens=p["max_tokens"], thinking=p["thinking"], effort=p["output_config"].get("effort", "not supported by this model")); d["calls"] += 1
        if k in done: d["answered"] += 1; d["input_tokens"] += done[k]["in"]; d["output_tokens"] += done[k]["out"]; d["models_returned"].add(done[k]["model"])
    usd = sum((d["input_tokens"] * PRICE[g.split("-")[1]][0] + d["output_tokens"] * PRICE[g.split("-")[1]][1]) / 2e6 for g, d in groups.items())
    for d in groups.values(): d["models_returned"] = sorted(d["models_returned"])
    man = {"generated": datetime.date.today().isoformat(), "api": "Message Batches", "sdk": "anthropic " + anthropic.__version__, "system_prompt": None, "tools": None,
           "temperature": "not set (rejected by every model except Haiku 4.5); API default", "cost_usd": round(usd, 2),
           "prompts_sha256": hashlib.sha256(json.dumps({k: v["messages"] for k, v in sorted(sent.items())}, ensure_ascii=False).encode()).hexdigest(), "groups": groups}
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
    print(f"answered {sum(d['answered'] for d in groups.values())}/{len(sent)}, cost ${usd:.2f}")


def spent():
    return sum((r["in"] * PRICE[r["id"].split("-")[1]][0] + r["out"] * PRICE[r["id"].split("-")[1]][1]) / 2e6 for r in load_done().values())


def estimate(client, reqs):
    """Exact input tokens for #0 and a sample of #1; output guessed from the committed notes plus a thinking allowance."""
    import random
    tot = 0.0; cnt = lambda p: client.messages.count_tokens(model=p["model"], messages=p["messages"]).input_tokens
    groups = {}
    for k, p in reqs.items(): groups.setdefault("-".join(k.split("-")[:2]), []).append(p)
    print(f"{'group':<16}{'calls':>6}{'input tok':>11}{'output tok (guess)':>20}{'$ (batch)':>11}")
    for g, ps in groups.items():
        st, a = g.split("-"); s = ps if len(ps) < 12 else random.Random(0).sample(ps, 12); tin = sum(map(cnt, s)) / len(s) * len(ps)
        tout = {"notes0": 13000, "recall0": 5000, "as": 1300 if TIER(a) == "opus" else 420}[st] + THINK_GUESS[st]; tout *= len(ps)
        usd = (tin * PRICE[a][0] + tout * PRICE[a][1]) / 2e6; tot += usd; print(f"{g:<16}{len(ps):>6}{tin:>11.0f}{tout:>20.0f}{usd:>11.2f}")
    print(f"{'total':<16}{len(reqs):>6}{'':>31}{tot:>11.2f}"); return tot


def main():
    if not os.environ.get("ANTHROPIC_API_KEY"): raise SystemExit("set ANTHROPIC_API_KEY first")
    import anthropic
    client = anthropic.Anthropic(max_retries=5); os.makedirs(CACHE, exist_ok=True); notes = stage_notes()
    if "--run" not in sys.argv[1:]:
        # the recall calls read notes that do not exist yet: the committed ones stand in for the estimate
        old = {}
        for r in englib.load("msmarco", "notes.jsonl"):
            if r["condition"] == "default": old.setdefault(f"notes0-{r['author']}", {"data": {"notes": []}})["data"]["notes"].append({"fact_id": r["fact_id"], "note": r["text"]})
            old.setdefault(f"notes0-{r['author']}55", old[f"notes0-{r['author']}"])
        old["notes0-fable52"] = old["notes0-opus"]; done = load_done()
        usd = estimate(client, {k: v for k, v in {**notes, **stage_recall(old)}.items() if k not in done})
        print(f"dry run, nothing generated. Already spent ${spent():.2f}, total cap ${MAX_USD:.0f} (MAX_USD).", "OVER THE CAP" if spent() + usd > MAX_USD else ""); return
    if estimate(client, {k: v for k, v in notes.items() if k not in load_done()}) + spent() > MAX_USD: raise SystemExit("over MAX_USD, stopping")
    run_stage(client, notes); rec = stage_recall(load_done()); run_stage(client, rec); write_corpus({**notes, **rec})


if __name__ == "__main__": main()
