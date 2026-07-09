"""Dataset-agnostic engine. Usage: python scripts/engine.py <dataset> <phase>

Phases: source | generate | mine | analyze | report   (see docs/decisions/0004)
This file owns `source` (+ dispatch); generation and analysis live in gen_engine.py /
the parameterized analysis scripts, driven per-dataset by the DATASET env var.

Dataset #0 (msmarco) is the frozen baseline in corpus/public — `source` is a no-op for it.
QMSum #1: query-focused meeting summarization. Filter to transcripts <=3000 words (fit a
safe num_ctx=4096, single model resident), dedupe by source, target ~100 sources.
  corpus/qmsum/passages.jsonl   {fact_id, query, passage}   passage = human reference summary (= human note)
  corpus/qmsum/transcripts.jsonl{fact_id, source_text, query, human_note}   source_text = transcript (for generation)
"""
import sys, os, json, hashlib
sys.path.insert(0, os.path.dirname(__file__))
import englib

def _write(root, fname, rows):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, fname), "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):4d} -> {os.path.join(os.path.basename(root), fname)}")

def _finish(dataset, passages, sources):
    """passages.jsonl = {fact_id, query (human), passage (human note)} for the analysis scripts;
    sources.jsonl = {fact_id, source_text, query, human_note, forum} for the generate phase."""
    root = englib.corpus_root(dataset)
    _write(root, "passages.jsonl", passages)
    _write(root, "sources.jsonl", sources)
    import statistics as st
    sw = [len(s["source_text"].split()) for s in sources]; nw = [len(p["passage"].split()) for p in passages]
    print(f"  {dataset}: n={len(passages)}  source words median={int(st.median(sw))} max={max(sw)}  "
          f"human-note words median={int(st.median(nw))}  compression ~{int(st.median(sw)/max(1,st.median(nw)))}x")

def source_answersumm(target=150, wmin=400, wmax=1200, per_forum_cap=12):
    """QFS across 28 StackExchange communities → varied topics AND registers (no uniform tone).
    Stratified round-robin across forums so the sample isn't dominated by one community."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    from datasets import load_dataset
    def flatten_answers(ans):
        return " ".join(s.get("text", "") for a in ans for s in a.get("sents", []) if s.get("text"))
    def get_summary(sm):
        for item in sm:
            t = " ".join(str(x) for x in item) if isinstance(item, list) else str(item)
            if t.strip(): return t.strip()
        return ""
    ds = load_dataset("alexfabbri/answersumm", split="train")
    by_forum = {}
    for ex in ds:
        q = ex["question"]; src = flatten_answers(ex["answers"]); w = len(src.split())
        if not (wmin <= w <= wmax): continue
        summary = get_summary(ex["summaries"])
        if len(summary.split()) < 15: continue
        title = (q.get("title") or q.get("question") or "").strip()
        if not title: continue
        by_forum.setdefault(q.get("forum", "?"), []).append(
            {"source_text": src, "query": title, "human_note": summary, "forum": q.get("forum", "?")})
    forums = sorted(by_forum, key=lambda f: -len(by_forum[f]))
    passages, sources, taken = [], [], {f: 0 for f in forums}
    while len(sources) < target:
        progressed = False
        for f in forums:
            if len(sources) >= target: break
            if taken[f] < min(per_forum_cap, len(by_forum[f])):
                r = by_forum[f][taken[f]]; taken[f] += 1; progressed = True
                fid = f"as{len(sources):04d}"
                passages.append({"fact_id": fid, "query": r["query"], "passage": r["human_note"], "forum": r["forum"]})
                sources.append({"fact_id": fid, **r})
        if not progressed: break
    from collections import Counter
    print(f"  forums used: {dict(Counter(p['forum'].split('.')[0] for p in passages))}")
    _finish("answersumm", passages, sources)

def phase_source(dataset):
    if dataset in englib.BASELINE:
        p = os.path.join(englib.corpus_root(dataset), "passages.jsonl")
        print(f"  #0 baseline — source is a no-op; passages.jsonl {'present' if os.path.exists(p) else 'MISSING'} ({len(englib.facts(dataset))} facts)")
    elif dataset == "answersumm":
        source_answersumm()
    else:
        raise SystemExit(f"no source loader for dataset {dataset!r}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python scripts/engine.py <dataset> <source|generate|mine|analyze|report>"); raise SystemExit(1)
    dataset, phase = sys.argv[1], sys.argv[2]
    os.environ["DATASET"] = dataset
    print(f"[engine] dataset={dataset} phase={phase}  corpus={englib.corpus_root(dataset)}")
    if phase == "source": phase_source(dataset)
    else: print(f"  phase {phase!r} not wired in engine.py yet (see gen_engine.py / analysis_*.py)")
