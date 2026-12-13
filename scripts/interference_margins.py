"""How far apart were the notes in the interference test? If the tone-matched decoys sit
far below the gold in similarity, e5's immunity is trivial (it was never challenged).

For each (author, query-tone X, fact f) we measure, in e5 cosine:
  q·gold      — query vs the correct note (fact f, default tone)
  max q·decoy — query vs the BEST of the topically-nearest tone-X decoys (hard mode)
  gold·decoy  — how close the hardest decoys are to the gold in content
and the MARGIN = q·gold − max(q·decoy). Small margin + e5 still winning = a real test.
"""
import os, json, re
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import numpy as np
PUB=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\public"
def jl(p): return [json.loads(l) for l in open(os.path.join(PUB,p),encoding="utf-8")] if os.path.exists(os.path.join(PUB,p)) else []
NOTE={}; QUERY={}
for r in jl("notes.jsonl"):   NOTE.setdefault((r["author"],r["condition"]),{})[r["fact_id"]]=r["text"]
for r in jl("queries.jsonl"): QUERY.setdefault((r["author"],r["condition"]),{})[r["fact_id"]]=r["text"]
FACTS=[r["fact_id"] for r in jl("passages.jsonl")]
AUTH=["opus","sonnet","haiku"]; TONES=["formal","casual","terse","franglais"]; N=21

if __name__=="__main__":
    import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from sentence_transformers import SentenceTransformer
    loc=r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5=SentenceTransformer(loc if os.path.isdir(loc) else "intfloat/multilingual-e5-small",device="cpu")
    print("encoding…")
    NE={}; QE={}
    for (a,c),d in NOTE.items():
        for f,t in d.items(): NE[(a,c,f)]=e5.encode(["passage: "+t],normalize_embeddings=True)[0]
    for (a,c),d in QUERY.items():
        for f,t in d.items(): QE[(a,c,f)]=e5.encode(["query: "+t],normalize_embeddings=True)[0]
    near={}
    for A in AUTH:
        fs=[f for f in FACTS if (A,"default",f) in NE]
        M=np.array([NE[(A,"default",f)] for f in fs]); S=M@M.T; np.fill_diagonal(S,-9)
        for i,f in enumerate(fs): near[(A,f)]=[fs[j] for j in np.argsort(-S[i])]
    qg=[]; qd=[]; gd=[]; margin=[]
    for A in AUTH:
        for X in TONES:
            for f in FACTS:
                if (A,X,f) not in QE or (A,"default",f) not in NE: continue
                q=QE[(A,X,f)]; gold=NE[(A,"default",f)]
                dec=[NE[(A,X,of)] for of in near[(A,f)] if (A,X,of) in NE][:N]
                if len(dec)<N: continue
                qgold=float(q@gold); qdec=[float(q@d) for d in dec]; gdec=[float(gold@d) for d in dec]
                qg.append(qgold); qd.append(max(qdec)); gd.append(max(gdec)); margin.append(qgold-max(qdec))
    qg=np.array(qg); qd=np.array(qd); gd=np.array(gd); margin=np.array(margin)
    print(f"\n=== e5 cosine structure in the HARD interference test (N={N} topically-nearest tone-matched decoys) ===")
    print(f"  query · gold (correct note)        : mean {qg.mean():.3f}  (sd {qg.std():.3f})")
    print(f"  query · best decoy (nearest, tone) : mean {qd.mean():.3f}  (sd {qd.std():.3f})")
    print(f"  gold  · best decoy (content sim)   : mean {gd.mean():.3f}  (max any {gd.max():.3f})")
    print(f"  MARGIN = q·gold − q·best-decoy     : mean {margin.mean():+.3f}  (sd {margin.std():.3f})")
    for thr in [0.10,0.05,0.02,0.0]:
        print(f"    trials with margin < {thr:>4}: {100*np.mean(margin<thr):5.1f}%   (margin<0 = a decoy actually beat the gold on similarity: {100*np.mean(margin<0):.1f}%)")
    print("\n  read: a LARGE positive margin means the decoys sit well below the gold -> e5 was never")
    print("  really challenged (immunity is trivial). A SMALL margin with e5 still winning = real robustness.")
