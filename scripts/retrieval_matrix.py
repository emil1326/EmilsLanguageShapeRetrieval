"""Full note-author x query-author matrix on the public corpus (real human queries).

Fills the cell the earlier arms missed: the SAME note queried by its own author vs by
a human (opus-note x opus-query vs opus-note x human-query) — the original observation.

note-authors (columns): human (gold passage), opus, sonnet, haiku (rewrites, content fixed).
query-authors (rows):   human (MS MARCO query), opus, sonnet, haiku (their own queries).
For note-author A: corpus = A's notes + 3005-distractor pool. For query-author B, fact f:
rank A's note for f under B's query. e5 AND BM25. Diagonal = own author on both sides.

Headline contrast (averaged over the 3 model note-authors): self-query vs human-query,
e5 and BM25, and the residual — is any 'queries-its-own-note-better' effect lexical?
Offline, CPU.
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
PUB = os.path.join(REPO, "corpus", "public")
N_BOOT = 10000; BOOT_SEED = 20260704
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
def hit(r,k): return 1 if r<=k else 0
def rr(r): return 1.0/r
def boot_ci(vals, stat, n=N_BOOT, seed=BOOT_SEED):
    if not vals: return {"point":None,"lo":None,"hi":None,"n":0}
    rng=random.Random(seed); idx=list(range(len(vals)))
    dist=sorted(stat([vals[rng.choice(idx)] for _ in idx]) for _ in range(n))
    return {"point":stat(vals),"lo":dist[int(0.025*n)],"hi":dist[int(0.975*n)],"n":len(vals)}
def fmt(ci): return "n/a" if not ci or ci["point"] is None else f"{ci['point']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}]"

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

def run(e5):
    dist = jl(os.path.join(PUB, "hard_negatives.jsonl")) + jl(os.path.join(PUB, "distractors.jsonl"))
    dtext=[d["passage"] for d in dist]; dtok=[tok(t) for t in dtext]
    demb = e5.encode(["passage: "+t for t in dtext], normalize_embeddings=True, batch_size=64) if dtext else np.zeros((0,384))
    qtexts = sorted({t for B in AUTH for t in queries_by[B].values()})
    qemb = dict(zip(qtexts, e5.encode(["query: "+t for t in qtexts], normalize_embeddings=True, batch_size=64)))
    rec = {}  # (note_author, query_author, fact) -> {e5,bm25}
    for A in AUTH:
        A_facts=[f for f in fact_ids if f in notes_by[A]]; pos={f:i for i,f in enumerate(A_facts)}
        focus=[notes_by[A][f] for f in A_facts]
        bm=BM25([tok(t) for t in focus]+dtok)
        femb=e5.encode(["passage: "+t for t in focus], normalize_embeddings=True, batch_size=64)
        full=np.vstack([femb,demb]) if len(dtext) else femb
        for B in AUTH:
            for f in A_facts:
                q=queries_by[B].get(f)
                if q is None: continue
                rec[(A,B,f)]={"e5":rank_of(full@qemb[q],pos[f]),"bm25":rank_of(bm.scores(tok(q)),pos[f])}
    return rec

def cell(rec, A, B, metric, K):
    vals=[ (hit(rec[(A,B,f)][metric],K) if K else rr(rec[(A,B,f)][metric])) for f in fact_ids if (A,B,f) in rec]
    return float(np.mean(vals)) if vals else float("nan")

if __name__=="__main__":
    if not model_queries:
        print("model queries not assembled yet (corpus/public/queries.jsonl empty)."); raise SystemExit(0)
    print("loading e5-small (offline, cpu)...")
    from sentence_transformers import SentenceTransformer
    local=r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5=SentenceTransformer(local if os.path.isdir(local) else "intfloat/multilingual-e5-small", device="cpu")
    rec=run(e5)
    print(f"\nauthors: {AUTH}   facts: {len(fact_ids)}   (rows = query-author, cols = note-author)")
    for label,metric,K in [("HIT@1","e5",1),("MRR","e5",0),("HIT@1 (BM25)","bm25",1)]:
        print(f"\n=== {label} ===")
        print("  q\\note   " + "".join(f"{A:>9}" for A in AUTH))
        for B in AUTH:
            print(f"  {B:>7}  " + "".join(f"{cell(rec,A,B,metric,K):>9.3f}" for A in AUTH))
    # headline: over MODEL note-authors, self-query vs human-query vs other-model-query
    models=[a for a in AUTH if a!="human"]
    def paired(metric,K,qsel):
        v=[]
        for f in fact_ids:
            xs=[ (hit(rec[(A,A,f)][metric],K) if K else rr(rec[(A,A,f)][metric])) for A in models if (A,A,f) in rec]
            ys=[ (hit(rec[(A,qsel,f)][metric],K) if K else rr(rec[(A,qsel,f)][metric])) for A in models if (A,qsel,f) in rec] if qsel!="other" \
                else [np.mean([(hit(rec[(A,B,f)][metric],K) if K else rr(rec[(A,B,f)][metric])) for B in models if B!=A and (A,B,f) in rec]) for A in models if any((A,B,f) in rec for B in models if B!=A)]
            if xs and ys: v.append((np.mean(xs), np.mean(ys)))
        return v
    print("\n=== model-note diagonal (own query) vs ... (HIT@1 and MRR; gap = self - other) ===")
    for metric in ["e5","bm25"]:
        for K,klab in [(1,"HIT@1"),(0,"MRR")]:
            g=lambda p: np.mean([a-b for a,b in p])
            vs_h=boot_ci(paired(metric,K,"human"), g); vs_o=boot_ci(paired(metric,K,"other"), g)
            print(f"  [{metric} {klab}]  self-vs-HUMAN {fmt(vs_h)} (n={vs_h['n']})   self-vs-other-model {fmt(vs_o)}")
    # residual for self-vs-human (e5 gap - bm25 gap), matched per fact
    def selfhuman(metric,K):
        d={}
        for f in fact_ids:
            xs=[ (hit(rec[(A,A,f)][metric],K)) for A in models if (A,A,f) in rec]
            ys=[ (hit(rec[(A,"human",f)][metric],K)) for A in models if (A,"human",f) in rec]
            if xs and ys: d[f]=np.mean(xs)-np.mean(ys)
        return d
    for K,klab in [(1,"HIT@1"),(5,"HIT@5")]:
        e5d,bmd=selfhuman("e5",K),selfhuman("bm25",K)
        resid=[(e5d[f],bmd[f]) for f in fact_ids if f in e5d and f in bmd]
        r=boot_ci(resid, lambda p: np.mean([a-b for a,b in p]))
        print(f"  [{klab}] self-vs-human RESIDUAL (e5 gap - bm25 gap) {fmt(r)} (n={r['n']})  <- shape beyond lexical/informativeness")
    out={f"{A}|{B}": {"hit1":cell(rec,A,B,"e5",1),"mrr":cell(rec,A,B,"e5",0),"bm25_hit1":cell(rec,A,B,"bm25",1)} for A in AUTH for B in AUTH}
    json.dump(out, open(os.path.join(REPO,"results","retrieval_matrix.json"),"w"), indent=2)
    print("\nsaved -> results/retrieval_matrix.json")
