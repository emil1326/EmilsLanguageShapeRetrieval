"""Complete self-recall analysis: ALL six model authors, own-note recall queries.

Every author (opus/sonnet/haiku/llama/qwen/gemma) writes a recall query from its OWN
default note. For each fact the six same-content notes compete; each author's recall
query must pick its own out of the six (chance 1/6). Reports the full 6x6 who-picks-whose
matrix (e5 and BM25), per-author self-recall, and the e5-BM25 residual — plus the
cross-family-only (3), within-Claude-only (3) sub-competitions for comparison, all now
on the SAME recall-query footing (fixing the §6.4 Test-3 mismatch).

CPU, offline. Needs corpus/public/claude_recall.jsonl (Opus/Sonnet/Haiku own-note queries).
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import numpy as np
PUB=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\public"
RES=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\results"
N_BOOT=10000; SEED=int(os.environ.get("BOOT_SEED","20260707"))
def jl(p): return [json.loads(l) for l in open(os.path.join(PUB,p),encoding="utf-8")] if os.path.exists(os.path.join(PUB,p)) else []
_w=re.compile(r"\w+",re.UNICODE)
def tok(s): return _w.findall(s.lower())
class BM25:
    def __init__(s,docs,k1=1.5,b=.75):
        s.k1=k1;s.b=b;s.tf=[];s.len=[len(d) for d in docs];s.N=len(docs);s.avgdl=(sum(s.len)/s.N) if s.N else 0;df={}
        for d in docs:
            c={}
            for w in d: c[w]=c.get(w,0)+1
            s.tf.append(c)
            for w in c: df[w]=df.get(w,0)+1
        s.idf={w:math.log(1+(s.N-n+.5)/(n+.5)) for w,n in df.items()}
    def scores(s,q):
        out=np.zeros(s.N)
        for w in set(q):
            idf=s.idf.get(w)
            if idf is None: continue
            for i in range(s.N):
                f=s.tf[i].get(w,0)
                if f: out[i]+=idf*(f*(s.k1+1))/(f+s.k1*(1-s.b+s.b*s.len[i]/s.avgdl))
        return out
def boot(vals,n=N_BOOT,seed=SEED):
    if not vals: return (float('nan'),)*3
    rng=random.Random(seed); idx=list(range(len(vals)))
    d=sorted(np.mean([vals[rng.choice(idx)] for _ in idx]) for _ in range(n))
    return (float(np.mean(vals)),d[int(.025*n)],d[int(.975*n)])
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"

# ---- load notes (default) + recall queries (local + claude)
NOTE={}; RECALL={}
for r in jl("notes.jsonl"):
    if r["condition"]=="default": NOTE.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
for r in jl("local_notes.jsonl"): NOTE.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
for r in jl("local_recall.jsonl"):  RECALL.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
for r in jl("claude_recall.jsonl"): RECALL.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
FACTS=[r["fact_id"] for r in jl("passages.jsonl")]
AUTH=["opus","sonnet","haiku","llama3.2:3b","qwen3.5:4b","gemma4:e2b"]
LAB=["opus","sonnet","haiku","llama","qwen","gemma"]

def compete(e5, authors):
    """Returns pick matrix (query x note = rate ranked #1) for e5 and BM25, and per-(author) self 0/1 lists."""
    n=len(authors); Me=np.zeros((n,n)); Mb=np.zeros((n,n)); cnt=np.zeros((n,n))
    selfE={a:[] for a in authors}; selfB={a:[] for a in authors}
    for f in FACTS:
        notes=[NOTE.get(a,{}).get(f) for a in authors]
        if any(x is None for x in notes): continue
        demb=e5.encode(["passage: "+t for t in notes],normalize_embeddings=True,batch_size=8)
        bm=BM25([tok(t) for t in notes])
        for i,a in enumerate(authors):
            q=RECALL.get(a,{}).get(f)
            if q is None: continue
            qe=e5.encode(["query: "+q],normalize_embeddings=True)[0]
            pe=int(np.argmax(demb@qe)); pb=int(np.argmax(bm.scores(tok(q))))
            Me[i,pe]+=1; Mb[i,pb]+=1; cnt[i,:]+=1
            selfE[a].append(1 if pe==i else 0); selfB[a].append(1 if pb==i else 0)
    with np.errstate(invalid="ignore"): return Me/cnt, Mb/cnt, selfE, selfB

def report(e5, authors, labs, title, chance):
    Me,Mb,se,sb=compete(e5,authors)
    print(f"\n=== {title} (chance {chance:.3f}) ===")
    print("  self-recall (diagonal), e5 / bm25 / residual, per author:")
    allE=[]; allB=[]
    for a,l in zip(authors,labs):
        e=boot(se[a]); b=boot(sb[a]); r=boot([x-y for x,y in zip(se[a],sb[a])])
        allE+=se[a]; allB+=sb[a]
        print(f"    {l:>7}: e5 {fmt(e)}  bm25 {fmt(b)}  resid {fmt(r)}")
    print(f"  POOLED: e5 {fmt(boot(allE))}  bm25 {fmt(boot(allB))}  residual {fmt(boot([x-y for x,y in zip(allE,allB)]))}")
    return {"labels":labs,"e5_pick":Me.tolist(),"bm25_pick":Mb.tolist(),
            "pooled_e5":boot(allE),"pooled_bm25":boot(allB),"chance":chance}

if __name__=="__main__":
    if "opus" not in RECALL:
        print("claude_recall.jsonl missing — run/assemble the Claude recall workflow first."); raise SystemExit(0)
    from sentence_transformers import SentenceTransformer
    loc=r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5=SentenceTransformer(loc if os.path.isdir(loc) else "intfloat/multilingual-e5-small",device="cpu")
    out={}
    out["all6"]=report(e5, AUTH, LAB, "ALL SIX MODELS self-recall", 1/6)
    out["claude"]=report(e5, AUTH[:3], LAB[:3], "WITHIN-CLAUDE self-recall (recall queries)", 1/3)
    out["local"]=report(e5, AUTH[3:], LAB[3:], "CROSS-FAMILY (local) self-recall", 1/3)
    # full 6x6 matrix print
    Me=np.array(out["all6"]["e5_pick"])
    print("\n6x6 e5 who-picks-whose (row=query author, col=note author):")
    print("  "+"".join(f"{l:>8}" for l in LAB))
    for i,l in enumerate(LAB): print(f"{l:>7} "+"".join(f"{Me[i,j]:>8.3f}" for j in range(6)))
    os.makedirs(RES,exist_ok=True)
    json.dump(out, open(os.path.join(RES,"analysis_selfrecall.json"),"w"), indent=2, default=list)
    print("\nsaved -> results/analysis_selfrecall.json")
