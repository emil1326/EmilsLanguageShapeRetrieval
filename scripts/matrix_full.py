"""Full retrieval matrices across every author/family/tone, several metrics.

A) CROSS-AUTHOR retrieval matrix (rows = query-author, cols = note-author) over a realistic
   corpus (each note-author's notes + 8,828 mined hard negatives): HIT@1, HIT@5, MRR (e5).
   The diagonal is same-author. 7 authors: human, opus, sonnet, haiku, llama, qwen, gemma.
B) SAME-CONTENT competition matrices (cell = rate query-author picks note-author's note when
   only same-content notes compete): cross-family (recall queries), tones, within-Claude —
   each in e5 AND BM25, so the diagonal-minus-lexical is the shape read.

Writes markdown tables to results/matrices.md (+ json). CPU, offline.
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import numpy as np
PUB=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\public"
RES=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\results"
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
def rank_of(sc,pos): return int(np.where(np.argsort(-sc,kind="stable")==pos)[0][0])+1

# ---- load
NOTE={}; QUERY={}
for r in jl("notes.jsonl"):   NOTE.setdefault((r["author"],r["condition"]),{})[r["fact_id"]]=r["text"]
for r in jl("queries.jsonl"): QUERY.setdefault((r["author"],r["condition"],"query"),{})[r["fact_id"]]=r["text"]
for r in jl("local_notes.jsonl"):   NOTE.setdefault((r["author"],"default"),{})[r["fact_id"]]=r["text"]
for r in jl("local_queries.jsonl"): QUERY.setdefault((r["author"],"default","query"),{})[r["fact_id"]]=r["text"]
for r in jl("local_recall.jsonl"):  QUERY.setdefault((r["author"],"default","recall"),{})[r["fact_id"]]=r["text"]
for r in jl("passages.jsonl"):
    NOTE.setdefault(("human","default"),{})[r["fact_id"]]=r["passage"]
    QUERY.setdefault(("human","default","query"),{})[r["fact_id"]]=r["query"]
FACTS=[r["fact_id"] for r in jl("passages.jsonl")]

def md_table(title, rowlabs, collabs, cells, note=""):
    out=[f"**{title}**"+((" — "+note) if note else ""),"", "| q \\ note | "+" | ".join(collabs)+" |", "|"+"---|"*(len(collabs)+1)]
    for i,rl in enumerate(rowlabs):
        out.append("| **"+rl+"** | "+" | ".join(f"{cells[i][j]:.3f}" if cells[i][j]==cells[i][j] else "·" for j in range(len(collabs)))+" |")
    return "\n".join(out)+"\n"

def main():
    from sentence_transformers import SentenceTransformer
    loc=r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5=SentenceTransformer(loc if os.path.isdir(loc) else "intfloat/multilingual-e5-small",device="cpu")
    def qe(t): return e5.encode(["query: "+t],normalize_embeddings=True)[0]
    def pe(ts): return e5.encode(["passage: "+t for t in ts],normalize_embeddings=True,batch_size=64)
    md=["# Retrieval matrices\n"]

    # ---------- A) cross-author retrieval matrix (e5, hard-neg corpus) ----------
    core=[("human","default"),("opus","default"),("sonnet","default"),("haiku","default"),
          ("llama3.2:3b","default"),("qwen3.5:4b","default"),("gemma4:e2b","default")]
    labs=["human","opus","sonnet","haiku","llama","qwen","gemma"]
    print("encoding hard-negative pool (8,828)…")
    hard=[d["passage"] for d in jl("hard_negatives.jsonl")]
    hemb=pe(hard)
    # precompute all query embeddings (each author's own default/passage query)
    qcache={}
    for (a,c) in core:
        qk=(a,c,"query")
        for f in FACTS:
            t=QUERY.get(qk,{}).get(f)
            if t is not None and t not in qcache: qcache[t]=qe(t)
    H1=np.full((7,7),np.nan); H5=np.full((7,7),np.nan); MR=np.full((7,7),np.nan)
    for ci,(a,c) in enumerate(core):                    # column = note-author
        Afacts=[f for f in FACTS if f in NOTE.get((a,c),{})]
        demb=pe([NOTE[(a,c)][f] for f in Afacts]); pos={f:i for i,f in enumerate(Afacts)}
        full=np.vstack([demb,hemb])
        for ri,(qa,qc) in enumerate(core):              # row = query-author
            h1=[];h5=[];rr=[]
            for f in Afacts:
                t=QUERY.get((qa,qc,"query"),{}).get(f)
                if t is None: continue
                r=rank_of(full@qcache[t],pos[f]); h1.append(r==1); h5.append(r<=5); rr.append(1/r)
            if rr: H1[ri,ci]=np.mean(h1); H5[ri,ci]=np.mean(h5); MR[ri,ci]=np.mean(rr)
        print(f"  note={labs[ci]} done")
    md.append("## A. Cross-author retrieval (own natural query; corpus = author's notes + 8,828 hard negatives)\n")
    md.append(md_table("HIT@1 (e5)",labs,labs,H1,"diagonal = same author on both sides"))
    md.append(md_table("HIT@5 (e5)",labs,labs,H5))
    md.append(md_table("MRR (e5)",labs,labs,MR))

    # ---------- B) same-content competition matrices ----------
    def comp_matrix(groups, glabs, qkey_of, metric_bm=False):
        n=len(groups); M=np.zeros((n,n)); cnt=np.zeros((n,n))
        for f in FACTS:
            notes=[NOTE.get(g,{}).get(f) for g in groups]
            if any(x is None for x in notes): continue
            demb=pe(notes); bm=BM25([tok(t) for t in notes])
            for ri in range(n):                          # query-author (its own note is groups[ri])
                t=QUERY.get(qkey_of(ri),{}).get(f)
                if t is None: continue
                sc=bm.scores(tok(t)) if metric_bm else demb@qe(t)
                pick=int(np.argmax(sc))                  # which note this query ranks #1
                M[ri,pick]+=1; cnt[ri,:]+=1
        with np.errstate(invalid="ignore"): return M/cnt

    md.append("## B. Same-content competition — cell = rate query-author (row) ranks note-author (col) #1 (only same content competes)\n")
    fam=[("llama3.2:3b","default"),("qwen3.5:4b","default"),("gemma4:e2b","default")]; flab=["llama","qwen","gemma"]
    md.append(md_table("Cross-family, e5 (recall queries)",flab,flab,comp_matrix(fam,flab,lambda i:(fam[i][0],"default","recall")),"chance 0.333; diagonal = self-recall"))
    md.append(md_table("Cross-family, BM25 (recall queries)",flab,flab,comp_matrix(fam,flab,lambda i:(fam[i][0],"default","recall"),True)))
    tones=["formal","casual","terse","franglais"]
    # pool the tone competition across the 3 Claude authors -> average matrix
    def tone_matrix(bm=False):
        acc=None
        for A in ["opus","sonnet","haiku"]:
            g=[(A,t) for t in tones]; m=comp_matrix(g,tones,lambda i:(A,tones[i],"query"),bm)
            acc=m if acc is None else acc+m
        return acc/3
    md.append(md_table("Tone alignment, e5 (Claude, pooled)",tones,tones,tone_matrix(False),"chance 0.25; diagonal = tone match"))
    md.append(md_table("Tone alignment, BM25 (Claude, pooled)",tones,tones,tone_matrix(True)))
    aut=[("opus","default"),("sonnet","default"),("haiku","default")]; alab=["opus","sonnet","haiku"]
    md.append(md_table("Within-Claude author, e5 (default, own passage-query)",alab,alab,comp_matrix(aut,alab,lambda i:(aut[i][0],"default","query")),"chance 0.333"))

    os.makedirs(RES,exist_ok=True)
    open(os.path.join(RES,"matrices.md"),"w",encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    print("\nsaved -> results/matrices.md")

if __name__=="__main__": main()
