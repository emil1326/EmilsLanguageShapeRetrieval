"""Corrected instrument (Fable audit): SAME-CONTENT competition + OWN-NOTE queries.

Test 1 - CROSS-FAMILY self-recall: for each fact the notes from llama/qwen/gemma compete
         (same content). Does model A's RECALL query (written from A's own note) pick A's
         note? chance = 1/3.
Test 2 - TONE alignment (manufactured shape): for each fact+author the 4 tone-notes
         (formal/casual/terse/franglais) compete. Does a tone-X query pick the tone-X
         note? chance = 1/4. The strongest deliberate shape manipulation.
Test 3 - within-tone author self-preference (opus/sonnet/haiku, same content+tone).

e5 (semantic) vs BM25 (lexical); self-pick rate + fact-level bootstrap CI; the e5 and
BM25 self-pick share the SAME chance baseline so their difference is a clean shape read.
CPU, offline, no VRAM.
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
PUB = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\public"
N_BOOT = 10000; SEED = 20260707
def jl(p): return [json.loads(l) for l in open(os.path.join(PUB, p), encoding="utf-8")] if os.path.exists(os.path.join(PUB, p)) else []
_w = re.compile(r"\w+", re.UNICODE)
def tok(s): return _w.findall(s.lower())
class BM25:
    def __init__(s, docs, k1=1.5, b=0.75):
        s.k1=k1; s.b=b; s.tf=[]; s.len=[len(d) for d in docs]; s.N=len(docs); s.avgdl=(sum(s.len)/s.N) if s.N else 0; df={}
        for d in docs:
            c={}
            for w in d: c[w]=c.get(w,0)+1
            s.tf.append(c)
            for w in c: df[w]=df.get(w,0)+1
        s.idf={w: math.log(1+(s.N-n+0.5)/(n+0.5)) for w,n in df.items()}
    def scores(s,q):
        out=np.zeros(s.N)
        for w in set(q):
            idf=s.idf.get(w)
            if idf is None: continue
            for i in range(s.N):
                f=s.tf[i].get(w,0)
                if f: out[i]+=idf*(f*(s.k1+1))/(f+s.k1*(1-s.b+s.b*s.len[i]/s.avgdl))
        return out
def rank_of(sc, pos): return int(np.where(np.argsort(-sc, kind="stable")==pos)[0][0])+1
def boot(vals, n=N_BOOT, seed=SEED):
    if not vals: return (float('nan'),)*3
    rng=random.Random(seed); idx=list(range(len(vals)))
    d=sorted(np.mean([vals[rng.choice(idx)] for _ in idx]) for _ in range(n))
    return (float(np.mean(vals)), d[int(.025*n)], d[int(.975*n)])
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
def resid(e5s, bms):   # paired e5 - bm25 self-pick, per-trial, bootstrap CI
    return boot([a-b for a, b in zip(e5s, bms)])

# ---- load everything: NOTE[(author,cond)][fact]=text ; QUERY[(author,cond,qtype)][fact]=text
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

def compete(e5, groups, qkey):
    """groups: list of (author,cond) note-keys that compete per fact (same content).
    qkey: func(i)->(author,cond,qtype) query whose OWN note is groups[i]. Returns per-(fact,i)
    dicts with e5_self/bm_self (picked own note out of the group = rank 1)."""
    e5self=[]; bmself=[]; e5oth=[]; bmoth=[]
    for f in FACTS:
        notes=[NOTE.get(g,{}).get(f) for g in groups]
        if any(n is None for n in notes): continue
        demb=e5.encode(["passage: "+t for t in notes], normalize_embeddings=True, batch_size=8)
        bm=BM25([tok(t) for t in notes])
        for i in range(len(groups)):
            q=QUERY.get(qkey(i),{}).get(f)
            if q is None: continue
            qe=e5.encode(["query: "+q], normalize_embeddings=True)[0]
            e5r=rank_of(demb@qe, i); bmr=rank_of(bm.scores(tok(q)), i)
            e5self.append(1 if e5r==1 else 0); bmself.append(1 if bmr==1 else 0)
    return e5self, bmself

if __name__=="__main__":
    print("loading e5 (cpu)...")
    from sentence_transformers import SentenceTransformer
    loc=r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5=SentenceTransformer(loc if os.path.isdir(loc) else "intfloat/multilingual-e5-small", device="cpu")
    out={}

    # TEST 1: cross-family self-recall (own-note queries), chance 1/3
    fam=[("llama3.2:3b","default"),("qwen3.5:4b","default"),("gemma4:e2b","default")]
    e5s,bms=compete(e5, fam, lambda i:(fam[i][0],"default","recall"))
    print(f"\n=== TEST 1 — cross-family self-recall (own-note query picks own note / 3), chance=0.333 ===")
    print(f"  e5   self-pick {fmt(boot(e5s))}   (n={len(e5s)})")
    print(f"  bm25 self-pick {fmt(boot(bms))}")
    print(f"  RESIDUAL e5-bm25 (paired) {fmt(resid(e5s,bms))}   <- >0 = semantic self-pref beyond lexical")
    out["test1_crossfamily_recall"]={"e5":boot(e5s),"bm25":boot(bms),"resid":resid(e5s,bms),"chance":1/3,"n":len(e5s)}
    # also with passage-derived queries (informativeness confound) for contrast
    e5p,bmp=compete(e5, fam, lambda i:(fam[i][0],"default","query"))
    print(f"  [contrast, passage-query] e5 {fmt(boot(e5p))}  bm25 {fmt(boot(bmp))}")
    out["test1_crossfamily_passageq"]={"e5":boot(e5p),"bm25":boot(bmp)}

    # TEST 2: tone alignment (manufactured shape), chance 1/4, per Claude author then pooled
    tones=["formal","casual","terse","franglais"]
    allE=[]; allB=[]
    for A in ["opus","sonnet","haiku"]:
        grp=[(A,t) for t in tones]
        e5s,bms=compete(e5, grp, lambda i:(A,tones[i],"query"))
        allE+=e5s; allB+=bms
    print(f"\n=== TEST 2 — tone alignment (tone-X query picks tone-X note / 4), chance=0.250 ===")
    print(f"  e5   tone-match pick {fmt(boot(allE))}   (n={len(allE)})")
    print(f"  bm25 tone-match pick {fmt(boot(allB))}")
    print(f"  RESIDUAL e5-bm25 (paired) {fmt(resid(allE,allB))}")
    out["test2_tone_alignment"]={"e5":boot(allE),"bm25":boot(allB),"resid":resid(allE,allB),"chance":0.25,"n":len(allE)}

    # TEST 3: within-tone author self-preference (opus/sonnet/haiku, same content+tone), chance 1/3
    allE=[]; allB=[]
    for cond in ["default","formal","casual","terse","franglais"]:
        grp=[("opus",cond),("sonnet",cond),("haiku",cond)]
        e5s,bms=compete(e5, grp, lambda i:(grp[i][0],cond,"query"))
        allE+=e5s; allB+=bms
    print(f"\n=== TEST 3 — within-tone Claude author self-preference (own query picks own note / 3), chance=0.333 ===")
    print(f"  e5   self-pick {fmt(boot(allE))}   (n={len(allE)})")
    print(f"  bm25 self-pick {fmt(boot(allB))}")
    print(f"  RESIDUAL e5-bm25 (paired) {fmt(resid(allE,allB))}")
    out["test3_author_selfpref"]={"e5":boot(allE),"bm25":boot(allB),"resid":resid(allE,allB),"chance":1/3,"n":len(allE)}

    json.dump({k:{kk:(list(vv) if isinstance(vv,tuple) else vv) for kk,vv in v.items()} for k,v in out.items()},
              open(os.path.join(os.path.dirname(PUB),"..","results","analysis_quartet.json"),"w"), indent=2)
    print("\nsaved -> results/analysis_quartet.json")
