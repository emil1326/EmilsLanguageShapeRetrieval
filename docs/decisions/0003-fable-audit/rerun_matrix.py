"""Audit re-run of retrieval_matrix.py on the HARD corpus, saving PER-FACT records
(the original saved only cell means). Adds two instrumentations:
  - per-query max cosine to the hard-negative pool, by query author (mining-targeting check)
  - per-fact cross-author query cosine (collapse check, e5 space)
Identical retrieval logic to scripts/retrieval_matrix.py.
"""
import os, json, re, math
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
PUB = os.path.join(REPO, "corpus", "public")
OUT = os.path.join(REPO, ".audit_tmp")
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
_w = re.compile(r"\w+", re.UNICODE)
def tok(s): return _w.findall(s.lower())

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1=k1; self.b=b; self.tf=[]; self.len=[len(d) for d in docs]; self.N=len(docs)
        self.avgdl=(sum(self.len)/self.N) if self.N else 0.0; df={}
        for d in docs:
            c={}
            for w in d: c[w]=c.get(w,0)+1
            self.tf.append(c)
            for w in c: df[w]=df.get(w,0)+1
        self.idf={w: math.log(1+(self.N-n+0.5)/(n+0.5)) for w,n in df.items()}
    def scores(self, q):
        s=np.zeros(self.N)
        for w in set(q):
            idf=self.idf.get(w)
            if idf is None: continue
            for i in range(self.N):
                f=self.tf[i].get(w,0)
                if f: s[i]+=idf*(f*(self.k1+1))/(f+self.k1*(1-self.b+self.b*self.len[i]/self.avgdl))
        return s
def rank_of(sc, pos): return int(np.where(np.argsort(-sc, kind="stable")==pos)[0][0])+1

passages = jl(os.path.join(PUB, "passages.jsonl"))
fact_ids = [p["fact_id"] for p in passages]
model_notes = jl(os.path.join(PUB, "notes.jsonl"))
model_queries = jl(os.path.join(PUB, "queries.jsonl"))
fidelity = {(r["fact_id"], r["author"]): r.get("keep", True) for r in jl(os.path.join(REPO, "results", "fidelity_public.jsonl"))}

notes_by = {"human": {p["fact_id"]: p["passage"] for p in passages}}
for r in model_notes:
    if fidelity.get((r["fact_id"], r["author"]), True): notes_by.setdefault(r["author"], {})[r["fact_id"]] = r["text"]
queries_by = {"human": {p["fact_id"]: p["query"] for p in passages}}
for r in model_queries: queries_by.setdefault(r["author"], {})[r["fact_id"]] = r["text"]
AUTH = [a for a in ["human", "opus", "sonnet", "haiku"] if a in notes_by and a in queries_by]

print("loading e5-small (offline, cpu)...", flush=True)
from sentence_transformers import SentenceTransformer
local=r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
e5=SentenceTransformer(local if os.path.isdir(local) else "intfloat/multilingual-e5-small", device="cpu")

hard = jl(os.path.join(PUB, "hard_negatives.jsonl"))
rand = jl(os.path.join(PUB, "distractors.jsonl"))
dist = hard + rand
dtext=[d["passage"] for d in dist]; dtok=[tok(t) for t in dtext]
print(f"encoding {len(dtext)} distractors...", flush=True)
demb = e5.encode(["passage: "+t for t in dtext], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
qtexts = sorted({t for B in AUTH for t in queries_by[B].values()})
qemb = dict(zip(qtexts, e5.encode(["query: "+t for t in qtexts], normalize_embeddings=True, batch_size=64, show_progress_bar=False)))

# --- mining-targeting check: max cosine of each query to the HARD pool only ---
hemb = demb[:len(hard)]
targ = {}
for B in AUTH:
    sims = [float(np.max(hemb @ qemb[queries_by[B][f]])) for f in fact_ids if f in queries_by[B]]
    targ[B] = {"mean_max_sim_to_hardpool": float(np.mean(sims)), "n": len(sims)}
print("mining-targeting (mean over queries of max cosine to hard-negative pool):")
for B in AUTH: print(f"  {B:>6}: {targ[B]['mean_max_sim_to_hardpool']:.4f}")
json.dump(targ, open(os.path.join(OUT, "mining_targeting.json"), "w"), indent=2)

# --- query collapse in e5 space ---
from itertools import combinations
models=[a for a in AUTH if a!="human"]
mm=[]; mh=[]
for f in fact_ids:
    es=[qemb[queries_by[a][f]] for a in models if f in queries_by[a]]
    for x,y in combinations(es,2): mm.append(float(x@y))
    for x in es: mh.append(float(x@qemb[queries_by["human"][f]]))
print(f"query collapse (e5 cosine): model-model {np.mean(mm):.3f}   model-human {np.mean(mh):.3f}")
json.dump({"model_model_cos": float(np.mean(mm)), "model_human_cos": float(np.mean(mh))},
          open(os.path.join(OUT, "query_collapse_e5.json"), "w"), indent=2)

# --- full matrix with per-fact records ---
recs=[]
for A in AUTH:
    A_facts=[f for f in fact_ids if f in notes_by[A]]; pos={f:i for i,f in enumerate(A_facts)}
    focus=[notes_by[A][f] for f in A_facts]
    bm=BM25([tok(t) for t in focus]+dtok)
    femb=e5.encode(["passage: "+t for t in focus], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    full=np.vstack([femb,demb])
    print(f"note-author {A}: ranking...", flush=True)
    for B in AUTH:
        for f in A_facts:
            q=queries_by[B].get(f)
            if q is None: continue
            recs.append({"note":A,"query":B,"fact":f,
                         "e5":rank_of(full@qemb[q],pos[f]),
                         "bm25":rank_of(bm.scores(tok(q)),pos[f])})
with open(os.path.join(OUT, "records_hard.jsonl"), "w") as fh:
    for r in recs: fh.write(json.dumps(r)+"\n")
print(f"saved {len(recs)} records -> .audit_tmp/records_hard.jsonl")
