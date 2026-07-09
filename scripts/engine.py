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

def source_qmsum(max_words=3000, target=120):
    os.environ["HF_HUB_OFFLINE"] = "0"
    from datasets import load_dataset
    ds = load_dataset("pszemraj/qmsum-cleaned", split="train")
    root = englib.corpus_root("qmsum")
    passages, transcripts, seen = [], [], set()
    for ex in ds:
        inp, out = ex.get("input", ""), ex.get("output", "")
        if "\n" not in inp or not out.strip(): continue
        query, transcript = inp.split("\n", 1)
        query, transcript, summary = query.strip(), transcript.strip(), out.strip()
        if not query or len(transcript.split()) > max_words or len(transcript.split()) < 300: continue
        h = hashlib.md5(transcript[:400].encode("utf-8")).hexdigest()
        if h in seen: continue                     # dedupe by source
        seen.add(h)
        fid = f"qm{len(passages):04d}"
        passages.append({"fact_id": fid, "query": query, "passage": summary})   # passage = human note (summary)
        transcripts.append({"fact_id": fid, "source_text": transcript, "query": query, "human_note": summary})
        if len(passages) >= target: break
    _write(root, "passages.jsonl", passages)
    _write(root, "transcripts.jsonl", transcripts)
    import statistics as st
    tw = [len(t["source_text"].split()) for t in transcripts]; sw = [len(p["passage"].split()) for p in passages]
    print(f"  QMSum sources: n={len(passages)}  transcript words median={int(st.median(tw))} max={max(tw)}  "
          f"summary words median={int(st.median(sw))}  compression ~{int(st.median(tw)/max(1,st.median(sw)))}x")

def phase_source(dataset):
    if dataset in englib.BASELINE:
        p = os.path.join(englib.corpus_root(dataset), "passages.jsonl")
        print(f"  #0 baseline — source is a no-op; passages.jsonl {'present' if os.path.exists(p) else 'MISSING'} ({len(englib.facts(dataset))} facts)")
    elif dataset == "qmsum":
        source_qmsum()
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
