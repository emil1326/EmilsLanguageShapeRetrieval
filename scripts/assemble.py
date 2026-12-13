"""Assemble a generation-workflow output into the corpus schema.

Reads a Workflow task output JSON (the gen-s100 workflow returns {sets:[{kind, author,
condition, rows:[{fact_id, note|query}]}]}) and writes:
  corpus/notes.jsonl    : {fact_id, author, model_id, condition, text}
  corpus/queries.jsonl  : {fact_id, author, model_id, condition, text}   (kind=query)

model_id backfilled from the verified tier->version map (aliases drift; model_id is the
reproducible record). Idempotent per (fact_id, author, condition, kind): re-running with a
new output file merges/overwrites those keys.

Usage:  python scripts/assemble.py <workflow_output.json> [<more.json> ...]
"""
import os, json, sys

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
CORPUS = os.path.join(REPO, "corpus")
# verified 2026-07-04 via run transcripts (see memory); update if tiers are re-pinned
MODEL_ID = {"opus": "claude-opus-4-8", "sonnet": "claude-sonnet-5",
            "haiku": "claude-haiku-4-5-20251001", "llama": "llama3.2:3b"}

def load_sets(path):
    d = json.load(open(path, encoding="utf-8"))
    if isinstance(d, dict) and "result" in d: d = d["result"]
    if isinstance(d, dict) and "sets" in d: return d["sets"]
    if isinstance(d, list): return d
    raise SystemExit(f"no 'sets' found in {path}")

def read_jsonl(p): return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

def key(r, kind): return (r["fact_id"], r["author"], r.get("condition", "default"), kind)

def main(paths):
    notes = {key(r, "note"): r for r in read_jsonl(os.path.join(CORPUS, "notes.jsonl"))}
    queries = {key(r, "query"): r for r in read_jsonl(os.path.join(CORPUS, "queries.jsonl"))}
    added = {"note": 0, "query": 0}; sets_seen = []
    for path in paths:
        for s in load_sets(path):
            kind, A, C = s["kind"], s["author"], s.get("condition", "default")
            rows = s.get("rows", [])
            sets_seen.append((kind, A, C, len(rows)))
            for row in rows:
                fid = row["fact_id"]; text = row.get("note") or row.get("query") or row.get("text")
                if not text: continue
                rec = {"fact_id": fid, "author": A, "model_id": MODEL_ID.get(A, A),
                       "condition": C, "text": text.strip()}
                (notes if kind == "note" else queries)[key(rec, kind)] = rec
                added[kind] += 1
    with open(os.path.join(CORPUS, "notes.jsonl"), "w", encoding="utf-8") as f:
        for r in sorted(notes.values(), key=lambda r: (r["condition"], r["author"], r["fact_id"])):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(CORPUS, "queries.jsonl"), "w", encoding="utf-8") as f:
        for r in sorted(queries.values(), key=lambda r: (r["condition"], r["author"], r["fact_id"])):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("sets:", *[f"{k}:{A}:{C}({n})" for k, A, C, n in sets_seen])
    print(f"added rows: {added}   total notes={len(notes)} queries={len(queries)}")
    # coverage check
    from collections import Counter
    nc = Counter((r["author"], r["condition"]) for r in notes.values())
    print("notes per (author,condition):", dict(nc))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python scripts/assemble.py <workflow_output.json> [...]"); raise SystemExit(1)
    main(sys.argv[1:])
