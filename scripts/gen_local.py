"""Local cross-family generation via Ollama (notes + queries for the public passages).

Cross-family shape (gemma / qwen / llama) is where real divergence should live, and
optional LINGUISTIC-STYLE instructions manufacture shape on purpose. Resumable and
incremental (local CPU is slow): re-running skips rows already written.

Usage:
  python scripts/gen_local.py notes  <model> [style_key] [limit]
  python scripts/gen_local.py queries <model> [style_key] [limit]

Writes corpus/public/local_notes.jsonl / local_queries.jsonl with rows:
  {fact_id, author, model_id, condition, text}    author = "<model>[/<style_key>]"
"""
import os, json, sys, time, urllib.request, threading
from concurrent.futures import ThreadPoolExecutor

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
PUB = os.path.join(REPO, "corpus", "public")
OLLAMA = "http://localhost:11434/api/generate"

# linguistic-style instructions (manufactured shape). "" = the model's natural voice.
STYLES = {
    "default":  "",
    "formal":   "Write in a formal, academic register: full sentences, precise, no contractions, no slang.",
    "casual":   "Write super casually, like a text to a friend: contractions, lowercase ok, filler words, loose.",
    "terse":    "Write in terse note form: fragments, keywords, minimal words, no filler.",
    "franglais":"Write in Quebec franglais: English mixed with casual French words and expressions, informal.",
}

def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

def ollama(model, prompt, system, temperature=0.3, timeout=180):
    # think=False: qwen3.5 is a reasoning model; without this it spends the token budget
    # "thinking" and emits an empty answer. Ignored by non-reasoning models.
    body = {"model": model, "prompt": prompt, "system": system, "keep_alive": "30s",
            "stream": False, "think": False,
            "options": {"temperature": temperature, "num_ctx": 2048, "num_predict": 400}}
    def call(b):
        req = urllib.request.Request(OLLAMA, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()).get("response", "").strip()
    try:
        return call(body)
    except urllib.error.HTTPError:            # model may not accept think param -> retry without it
        body.pop("think", None)
        return call(body)

NOTE_SYS = ("You record facts into a personal memory as short notes. Given a passage, write ONE note that "
            "records the SAME information — same facts and numbers, add nothing, drop nothing — in 1-3 sentences. "
            "Output ONLY the note text, nothing else.")
QUERY_SYS = ("You search your own memory to recall a fact. Given a passage, write ONE short, realistic search "
             "query you would use to find it again — a query, not a summary; do not restate the whole thing. "
             "Output ONLY the query text, nothing else.")
# RECALL = the motivating scenario (Fable audit fix): query written FROM the model's OWN note, blind to the source.
RECALL_SYS = ("This is a note you wrote earlier in your memory. Later, you want to recall it. Write ONE short, "
              "realistic search query you would fire to find THIS note again — a query, not a summary, do not "
              "restate it. Output ONLY the query text, nothing else.")

def main(kind, model, style_key="default", limit=None):
    assert kind in ("notes", "queries", "recall") and style_key in STYLES
    author = model if style_key == "default" else f"{model}/{style_key}"
    # input source: passage (notes/queries) OR the model's OWN note (recall)
    if kind == "recall":
        own = [{"fact_id": r["fact_id"], "passage": r["text"]}
               for r in jl(os.path.join(PUB, "local_notes.jsonl")) if r["author"] == author]
        passages = own
    else:
        passages = jl(os.path.join(PUB, "passages.jsonl"))
    if limit: passages = passages[:int(limit)]
    outp = os.path.join(PUB, f"local_{'recall' if kind=='recall' else kind}.jsonl")
    done = {(r["fact_id"], r["author"]) for r in jl(outp)}
    sys_base = {"notes": NOTE_SYS, "queries": QUERY_SYS, "recall": RECALL_SYS}[kind]
    style = STYLES[style_key]
    system = sys_base + (("\nSTYLE: " + style) if style else "")
    todo = [p for p in passages if (p["fact_id"], author) not in done]
    workers = int(os.environ.get("GEN_WORKERS", "4"))
    lock = threading.Lock(); n = [0]; t0 = time.time()
    f = open(outp, "a", encoding="utf-8")
    label = "Note" if kind == "recall" else "Passage"
    def work(p):
        text = ""
        for attempt in range(2):                       # one retry on empty
            try:
                text = ollama(model, label + ":\n" + p["passage"], system)
            except Exception as e:
                print(f"  ! {p['fact_id']} failed: {e}"); text = ""
            if text.strip(): break
        text = text.strip().strip('"').split("\n")[0].strip() if kind in ("queries", "recall") else text.strip().strip('"')
        if not text.strip():
            print(f"  ! {p['fact_id']} empty after retry — skipping (will retry on re-run)"); return
        row = {"fact_id": p["fact_id"], "author": author, "model_id": model, "condition": style_key, "text": text}
        with lock:
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush(); n[0] += 1
            if n[0] % 20 == 0: print(f"  {author} {kind}: {n[0]}/{len(todo)} ({(time.time()-t0)/n[0]:.2f}s/item, x{workers})")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, todo))
    f.close()
    print(f"DONE {author} {kind}: +{n[0]} rows in {time.time()-t0:.0f}s -> {os.path.basename(outp)}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python scripts/gen_local.py notes|queries <model> [style_key] [limit]")
        print("styles:", list(STYLES)); raise SystemExit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "default",
         sys.argv[4] if len(sys.argv) > 4 else None)
