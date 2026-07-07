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

REPO = r"F:\vsCode\EmilsExperiments\EmilsLanguageShapeRetrieval"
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
    body = json.dumps({"model": model, "prompt": prompt, "system": system, "keep_alive": "10m",
                       "stream": False, "options": {"temperature": temperature}}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["response"].strip()

NOTE_SYS = ("You record facts into a personal memory as short notes. Given a passage, write ONE note that "
            "records the SAME information — same facts and numbers, add nothing, drop nothing — in 1-3 sentences. "
            "Output ONLY the note text, nothing else.")
QUERY_SYS = ("You search your own memory to recall a fact. Given a passage, write ONE short, realistic search "
             "query you would use to find it again — a query, not a summary; do not restate the whole thing. "
             "Output ONLY the query text, nothing else.")

def main(kind, model, style_key="default", limit=None):
    assert kind in ("notes", "queries") and style_key in STYLES
    passages = jl(os.path.join(PUB, "passages.jsonl"))
    if limit: passages = passages[:int(limit)]
    author = model if style_key == "default" else f"{model}/{style_key}"
    outp = os.path.join(PUB, f"local_{kind}.jsonl")
    done = {(r["fact_id"], r["author"]) for r in jl(outp)}
    sys_base = NOTE_SYS if kind == "notes" else QUERY_SYS
    style = STYLES[style_key]
    system = sys_base + (("\nSTYLE: " + style) if style else "")
    todo = [p for p in passages if (p["fact_id"], author) not in done]
    workers = int(os.environ.get("GEN_WORKERS", "4"))
    lock = threading.Lock(); n = [0]; t0 = time.time()
    f = open(outp, "a", encoding="utf-8")
    def work(p):
        try:
            text = ollama(model, "Passage:\n" + p["passage"], system)
        except Exception as e:
            print(f"  ! {p['fact_id']} failed: {e}"); return
        text = text.strip().strip('"').split("\n")[0].strip() if kind == "queries" else text.strip().strip('"')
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
