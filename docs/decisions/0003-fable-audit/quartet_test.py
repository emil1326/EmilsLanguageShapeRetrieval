"""Same-fact competition test (the instrument the study never ran).
For each fact, the 3 model rewrites are IDENTICAL in content, differing only in phrasing.
Rank them against each query-author's query (e5). If query-author B's query ranks B's own
note above the other two more often than chance (1/3), phrasing alignment (shape) is real
and was hidden by the corpus-level design. Lexical control: same test under BM25
(idf from all 450 notes). Also the paired contrast: P(B picks B's note) vs
P(other model's query picks B's note) — controls for generically-attractive notes.
Ceiling-free, informativeness-free by construction.
"""
import os, json, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, re, math

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
PUB = os.path.join(REPO, "corpus", "public")
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
_w = re.compile(r"\w+", re.UNICODE)
def tok(s): return _w.findall(s.lower())

passages = jl(os.path.join(PUB, "passages.jsonl"))
notes = jl(os.path.join(PUB, "notes.jsonl"))
queries = jl(os.path.join(PUB, "queries.jsonl"))
fid = {(r["fact_id"], r["author"]): r.get("keep", True) for r in jl(os.path.join(REPO, "results", "fidelity_public.jsonl"))}
MODELS = ["opus", "sonnet", "haiku"]

nb = {}
for r in notes:
    if fid.get((r["fact_id"], r["author"]), True): nb.setdefault(r["author"], {})[r["fact_id"]] = r["text"]
qb = {"human": {p["fact_id"]: p["query"] for p in passages}}
for r in queries: qb.setdefault(r["author"], {})[r["fact_id"]] = r["text"]
facts = [p["fact_id"] for p in passages if all(f_ in nb[m] for m in MODELS for f_ in [p["fact_id"]])]
print(f"facts with all 3 model notes: {len(facts)}")

print("loading e5 (cpu)...", flush=True)
from sentence_transformers import SentenceTransformer
local = r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
e5 = SentenceTransformer(local, device="cpu")

ntexts = [(m, f, nb[m][f]) for m in MODELS for f in facts]
nemb = e5.encode(["passage: " + t for _, _, t in ntexts], normalize_embeddings=True, batch_size=64)
NE = {(m, f): v for (m, f, _), v in zip(ntexts, nemb)}
qtexts = sorted({qb[b][f] for b in ["human"] + MODELS for f in facts if f in qb[b]})
qemb = dict(zip(qtexts, e5.encode(["query: " + t for t in qtexts], normalize_embeddings=True, batch_size=64)))

# BM25 idf over all model notes
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1=k1; self.b=b; self.docs=[{w: d.count(w) for w in set(d)} for d in docs]
        self.len=[len(d) for d in docs]; self.N=len(docs); self.avgdl=sum(self.len)/self.N
        df={}
        for d in self.docs:
            for w in d: df[w]=df.get(w,0)+1
        self.idf={w: math.log(1+(self.N-n+0.5)/(n+0.5)) for w,n in df.items()}
    def score_doc(self, q, di):
        d=self.docs[di]; s=0.0
        for w in set(q):
            f=d.get(w,0); idf=self.idf.get(w)
            if f and idf: s+=idf*(f*(self.k1+1))/(f+self.k1*(1-self.b+self.b*self.len[di]/self.avgdl))
        return s
alldocs=[tok(nb[m][f]) for m in MODELS for f in facts]
bm=BM25(alldocs)
BIDX={(m,f): i for i,(m,f,_) in enumerate(ntexts)}

def winner(qa, f, metric):
    q = qb[qa].get(f)
    if q is None: return None
    if metric == "e5":
        sims = [(float(qemb[q] @ NE[(m, f)]), m) for m in MODELS]
    else:
        tq = tok(q); sims = [(bm.score_doc(tq, BIDX[(m, f)]), m) for m in MODELS]
    sims.sort(reverse=True)
    if sims[0][0] == sims[1][0]: return "tie"
    return sims[0][1]

rng = random.Random(20260707)
def boot_ci(vals, n=10000):
    if not vals: return (float("nan"),)*3
    pt = float(np.mean(vals))
    dist = sorted(float(np.mean([vals[rng.randrange(len(vals))] for _ in vals])) for _ in range(n))
    return pt, dist[int(0.025*n)], dist[int(0.975*n)]

for metric in ["e5", "bm25"]:
    print(f"\n=== {metric}: among the 3 same-content model notes, whose is ranked #1? ===")
    picks = {qa: [winner(qa, f, metric) for f in facts] for qa in ["human"] + MODELS}
    for qa in ["human"] + MODELS:
        row = {m: picks[qa].count(m) for m in MODELS}; row["tie"] = picks[qa].count("tie")
        print(f"  {qa:>6} query picks: {row}")
    # self-pick rate vs chance, pooled + per author
    pooled = []
    for b in MODELS:
        v = [1 if w == b else 0 for w in picks[b] if w is not None]
        pooled += v
        pt, lo, hi = boot_ci(v)
        print(f"  self-pick {b:>6}: {pt:.3f} [{lo:.3f}, {hi:.3f}] vs chance 0.333")
    pt, lo, hi = boot_ci(pooled)
    print(f"  self-pick POOLED: {pt:.3f} [{lo:.3f}, {hi:.3f}] vs chance 0.333  (n={len(pooled)})")
    # paired contrast: P(B picks B) - P(other model query picks B's note), per fact
    diffs = []
    for i, f in enumerate(facts):
        for b in MODELS:
            wb = picks[b][i]
            others = [picks[c][i] for c in MODELS if c != b]
            if wb is None or any(o is None for o in others): continue
            diffs.append((1 if wb == b else 0) - np.mean([1 if o == b else 0 for o in others]))
    pt, lo, hi = boot_ci(diffs)
    print(f"  PAIRED self-vs-other-query pick of same note: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={len(diffs)})")
