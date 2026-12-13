"""Tone interference (Emil's idea): can tone-matched WRONG notes bury the right one?

Setup per trial: a query in tone X; the GOLD (correct note for that fact) written in the
DEFAULT tone — i.e. right answer, wrong tone; and N DISTRACTORS that are OTHER facts'
notes written in tone X — i.e. wrong answers, right tone. We sweep N and compare against
a control where the N distractors are in the DEFAULT tone (no tone match). The gap
(control HIT − matched HIT) is how much sharing the query's tone lets a wrong note
outrank the correct one. e5 and BM25.

Precomputes all note/query embeddings once; trials reuse them. CPU, seeded.
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import numpy as np
PUB=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\public"
RES=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\results"
SEED=20260707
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

NOTE={}; QUERY={}
for r in jl("notes.jsonl"):   NOTE.setdefault((r["author"],r["condition"]),{})[r["fact_id"]]=r["text"]
for r in jl("queries.jsonl"): QUERY.setdefault((r["author"],r["condition"]),{})[r["fact_id"]]=r["text"]
FACTS=[r["fact_id"] for r in jl("passages.jsonl")]
AUTH=["opus","sonnet","haiku"]; TONES=["formal","casual","terse","franglais"]
NS=[1,2,3,5,8,13,21]

if __name__=="__main__":
    from sentence_transformers import SentenceTransformer
    loc=r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5=SentenceTransformer(loc if os.path.isdir(loc) else "intfloat/multilingual-e5-small",device="cpu")
    print("precomputing embeddings…")
    NE={}; NT={}; QE={}
    for (a,c),d in NOTE.items():
        for f,t in d.items():
            NE[(a,c,f)]=e5.encode(["passage: "+t],normalize_embeddings=True)[0]; NT[(a,c,f)]=tok(t)
    for (a,c),d in QUERY.items():
        for f,t in d.items(): QE[(a,c,f)]=e5.encode(["query: "+t],normalize_embeddings=True)[0]
    # nearest OTHER facts per fact (by default-note similarity, per author) for the HARD mode
    near={}
    for A in AUTH:
        fs=[f for f in FACTS if (A,"default",f) in NE]
        M=np.array([NE[(A,"default",f)] for f in fs]); S=M@M.T; np.fill_diagonal(S,-9)
        for i,f in enumerate(fs): near[(A,f)]=[fs[j] for j in np.argsort(-S[i])]
    rng=random.Random(SEED)
    out={}
    for mode in ["random","hard"]:
        res={N:{"matched":{"e5":[],"bm25":[]},"control":{"e5":[],"bm25":[]}} for N in NS}
        for A in AUTH:
            for X in TONES:
                for f in FACTS:
                    if (A,X,f) not in QE or (A,"default",f) not in NE: continue
                    q=QE[(A,X,f)]; qt=tok(QUERY[(A,X)][f])
                    gold_e=NE[(A,"default",f)]; gold_t=NT[(A,"default",f)]
                    pool=[of for of in FACTS if of!=f and (A,X,of) in NE and (A,"default",of) in NE]
                    if mode=="random": rng.shuffle(pool); ordered=pool
                    else: ordered=[of for of in near[(A,f)] if of in set(pool)]   # topically nearest first
                    for N in NS:
                        dn=ordered[:N]
                        if len(dn)<N: continue
                        for cond,tone in [("matched",X),("control","default")]:
                            de=[NE[(A,tone,of)] for of in dn]; dt=[NT[(A,tone,of)] for of in dn]
                            emb=np.vstack([gold_e]+de); e5r=int(np.where(np.argsort(-(emb@q))==0)[0][0])+1
                            bm=BM25([gold_t]+dt); bmr=int(np.where(np.argsort(-bm.scores(qt))==0)[0][0])+1
                            res[N][cond]["e5"].append(1 if e5r==1 else 0)
                            res[N][cond]["bm25"].append(1 if bmr==1 else 0)
        print(f"\n=== GOLD@1 (correct note, DEFAULT tone) vs N distractors — {mode.upper()} distractors ===")
        print(f"  {'N':>3} | {'e5 match':>9} {'e5 ctrl':>9} {'e5 gap':>8} | {'bm25 mat':>9} {'bm25 ctl':>9} {'bm25 gap':>8}")
        out[mode]={}
        for N in NS:
            em=np.mean(res[N]["matched"]["e5"]); ec=np.mean(res[N]["control"]["e5"])
            bm=np.mean(res[N]["matched"]["bm25"]); bc=np.mean(res[N]["control"]["bm25"])
            out[mode][N]={"e5_matched":em,"e5_control":ec,"e5_gap":ec-em,"bm25_matched":bm,"bm25_control":bc,"bm25_gap":bc-bm}
            print(f"  {N:>3} | {em:>9.3f} {ec:>9.3f} {ec-em:>+8.3f} | {bm:>9.3f} {bc:>9.3f} {bc-bm:>+8.3f}")
    print("\n  gap>0 => tone-matched wrong notes bury the correct note. 'hard' = topically-nearest decoys (e5 actually stressed).")
    os.makedirs(RES,exist_ok=True); json.dump(out,open(os.path.join(RES,"analysis_interference.json"),"w"),indent=2)
    print("saved -> results/analysis_interference.json")
