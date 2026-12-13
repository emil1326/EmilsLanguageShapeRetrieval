"""Does self-recall depend on model SIZE? Same-content competition across a Qwen2.5 size
ladder (0.5B / 1.5B / 3B / 7B / 14B — same family, instruct, only size varies).

Each size rewrites the 150 passages (content fixed) and writes an own-note recall query;
the five same-content notes compete and each size's query must pick its own (chance 1/5).
Reports per-size self-recall (e5, BM25, residual) and the trend vs log-parameters — does a
smaller model carry a stronger, more semantically-distinct own-voice fingerprint?
CPU, offline.
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import numpy as np
PUB=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\public"
RES=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\results"
N_BOOT=10000; SEED=int(os.environ.get("BOOT_SEED","20260708"))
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
def boot(v,n=N_BOOT,seed=SEED):
    if not v: return (float('nan'),)*3
    rng=random.Random(seed); idx=list(range(len(v)))
    d=sorted(np.mean([v[rng.choice(idx)] for _ in idx]) for _ in range(n))
    return (float(np.mean(v)),d[int(.025*n)],d[int(.975*n)])
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"

SIZES=[("qwen2.5:0.5b",0.5),("qwen2.5:1.5b",1.5),("qwen2.5:3b",3.0),("qwen2.5:7b",7.0),("qwen2.5:14b",14.0)]
NOTE={}; RECALL={}
for r in jl("local_notes.jsonl"):  NOTE.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
for r in jl("local_recall.jsonl"): RECALL.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
FACTS=[r["fact_id"] for r in jl("passages.jsonl")]

if __name__=="__main__":
    import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    have=[a for a,_ in SIZES if a in NOTE and a in RECALL]
    if len(have)<2:
        print("need >=2 sizes generated; have:", have, "\nrun gen_size_ladder.sh first."); raise SystemExit(0)
    from sentence_transformers import SentenceTransformer
    loc=r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5=SentenceTransformer(loc if os.path.isdir(loc) else "intfloat/multilingual-e5-small",device="cpu")
    authors=[a for a,_ in SIZES if a in have]; sizes=[s for a,s in SIZES if a in have]
    selfE={a:[] for a in authors}; selfB={a:[] for a in authors}; M=np.zeros((len(authors),len(authors))); cnt=np.zeros((len(authors),len(authors)))
    for f in FACTS:
        notes=[NOTE.get(a,{}).get(f) for a in authors]
        if any(x is None for x in notes): continue
        demb=e5.encode(["passage: "+t for t in notes],normalize_embeddings=True,batch_size=8); bm=BM25([tok(t) for t in notes])
        for i,a in enumerate(authors):
            q=RECALL.get(a,{}).get(f)
            if q is None: continue
            qe=e5.encode(["query: "+q],normalize_embeddings=True)[0]
            pe=int(np.argmax(demb@qe)); pb=int(np.argmax(bm.scores(tok(q))))
            M[i,pe]+=1; cnt[i,:]+=1
            selfE[a].append(1 if pe==i else 0); selfB[a].append(1 if pb==i else 0)
    chance=1/len(authors)
    print(f"\n=== SIZE ladder self-recall (Qwen2.5, same-content competition, chance {chance:.3f}) ===")
    print(f"  {'size':>7} {'params':>7} | {'e5 self':>18} {'bm25 self':>18} {'residual':>18}")
    rows=[]
    for a,sz in zip(authors,sizes):
        e=boot(selfE[a]); b=boot(selfB[a]); r=boot([x-y for x,y in zip(selfE[a],selfB[a])])
        rows.append((sz,e[0],b[0],r[0]))
        print(f"  {a.split(':')[1]:>7} {sz:>6.1f}B | {fmt(e):>18} {fmt(b):>18} {fmt(r):>18}")
    with np.errstate(invalid="ignore"): Mp=M/cnt
    print("\n  who-picks-whose (e5, row=query size, col=note size):")
    print("        "+"".join(f"{a.split(':')[1]:>7}" for a in authors))
    for i,a in enumerate(authors): print(f"  {a.split(':')[1]:>6} "+"".join(f"{Mp[i,j]:>7.3f}" for j in range(len(authors))))
    lp=np.log([r[0] for r in rows]);
    for lab,col in [("e5 self",1),("residual",3)]:
        y=np.array([r[col] for r in rows])
        if len(y)>=3 and np.std(y)>0:
            rho=np.corrcoef(lp,y)[0,1]; print(f"\n  trend {lab} vs log(params): Pearson r = {rho:+.2f}  (negative = smaller models self-recall more)")
    json.dump({"authors":authors,"sizes":sizes,"rows":rows,"pick_e5":Mp.tolist()},open(os.path.join(RES,"analysis_size.json"),"w"),indent=2,default=list)
    print("\nsaved -> results/analysis_size.json")
