"""Audit text-side checks (no embedder needed):
1. Query collapse: cross-author Jaccard of model queries per fact (is the public probe
   as degenerate as the vault one, 0.55 Jaccard / 0.95 cosine?).
2. Informativeness: fraction of query tokens found in the gold passage (human vs model),
   and query lengths.
3. Query-vs-own-note vs query-vs-other-notes token overlap (is 'self' lexically closer?).
"""
import json, re, os
from itertools import combinations

PUB = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\public"
_w = re.compile(r"\w+", re.UNICODE)
def tok(s): return set(_w.findall(s.lower()))
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]

passages = jl(os.path.join(PUB, "passages.jsonl"))
queries = jl(os.path.join(PUB, "queries.jsonl"))
notes = jl(os.path.join(PUB, "notes.jsonl"))

pas = {p["fact_id"]: p["passage"] for p in passages}
hq = {p["fact_id"]: p["query"] for p in passages}
mq = {}
for r in queries: mq.setdefault(r["author"], {})[r["fact_id"]] = r["text"]
mn = {}
for r in notes: mn.setdefault(r["author"], {})[r["fact_id"]] = r["text"]
models = sorted(mq)
print("model query authors:", models, " n per author:", {a: len(mq[a]) for a in models})

def jac(a, b):
    A, B = tok(a), tok(b)
    return len(A & B) / len(A | B) if A | B else 0.0

# 1. cross-author query Jaccard (model-model) and model-human
mm, mh = [], []
for f in pas:
    qs = [mq[a][f] for a in models if f in mq[a]]
    for x, y in combinations(qs, 2): mm.append(jac(x, y))
    for x in qs: mh.append(jac(x, hq[f]))
import statistics as st
print(f"\n1. QUERY COLLAPSE  model-model Jaccard: mean {st.mean(mm):.3f} median {st.median(mm):.3f}")
print(f"                   model-human Jaccard: mean {st.mean(mh):.3f} median {st.median(mh):.3f}")

# 2. informativeness: query-token coverage in gold passage + length
def cover(q, p):
    Q = tok(q)
    return len(Q & tok(p)) / len(Q) if Q else 0.0
hc = [cover(hq[f], pas[f]) for f in pas]
print(f"\n2. INFORMATIVENESS (query tokens found in gold human passage)")
print(f"   human queries : coverage mean {st.mean(hc):.3f}   len mean {st.mean([len(tok(hq[f])) for f in pas]):.1f} tokens")
for a in models:
    cc = [cover(mq[a][f], pas[f]) for f in pas if f in mq[a]]
    ll = [len(tok(mq[a][f])) for f in pas if f in mq[a]]
    print(f"   {a:>6} queries: coverage mean {st.mean(cc):.3f}   len mean {st.mean(ll):.1f} tokens")
# coverage vs own note (the note the model wrote)
print(f"\n   coverage of model query in ITS OWN author's note vs in gold passage:")
for a in models:
    own = [cover(mq[a][f], mn[a][f]) for f in pas if f in mq[a] and f in mn.get(a, {})]
    print(f"   {a:>6}: own-note coverage {st.mean(own):.3f}")

# 3. is the model query lexically closer to its own note than to other models' notes?
print(f"\n3. SELF-LEXICAL-PROXIMITY (query Jaccard vs own note - vs other models' notes)")
for a in models:
    d = []
    for f in pas:
        if f not in mq[a] or f not in mn.get(a, {}): continue
        others = [jac(mq[a][f], mn[b][f]) for b in models if b != a and f in mn.get(b, {})]
        if others: d.append(jac(mq[a][f], mn[a][f]) - st.mean(others))
    print(f"   {a:>6}: mean delta {st.mean(d):+.4f}")

# sample of queries for one fact, eyeball
f0 = passages[0]["fact_id"]
print(f"\nsample fact {f0}:")
print("  human :", hq[f0])
for a in models: print(f"  {a:>6}:", mq[a].get(f0, "?"))
