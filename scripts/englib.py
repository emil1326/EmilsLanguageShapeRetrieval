"""Shared engine library — dataset-parameterized paths + the analysis primitives.

Primitives (BM25, boot, rank_of, e5 prefixes/constants) are copied BYTE-IDENTICAL from the
original standalone scripts so that retrofitting dataset #0 through this library reproduces
the frozen numbers exactly (see 0004 Part 7). Do not "improve" the math here.
One exception, 2026-12-14: BM25.scores sums in a fixed order and rounds to 12 decimals, so that a tie always goes
to the first author listed. Every committed row of the ledgers and control files recomputes to the same value.

Dataset naming: #0 baseline lives in corpus/public (unchanged); every new dataset lives in
corpus/<name>/. Results: #0 stays flat in results/ (back-compat with the paper); new datasets
go to results/<name>/.
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
E5_LOC = r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
N_BOOT = 10000
BASELINE = ("msmarco", "public", "#0", "")

def dataset_name():         return os.environ.get("DATASET", "msmarco")
def boot_seed():            return int(os.environ.get("BOOT_SEED", "20260707"))
def corpus_root(ds=None):
    ds = ds if ds is not None else dataset_name()
    return os.path.join(REPO, "corpus", "public" if ds in BASELINE else ds)
def results_root(ds=None):
    ds = ds if ds is not None else dataset_name()
    r = os.path.join(REPO, "results") if ds in BASELINE else os.path.join(REPO, "results", ds)
    os.makedirs(r, exist_ok=True); return r

def jl(path):               return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []
def load(ds, fname):        return jl(os.path.join(corpus_root(ds), fname))

_w = re.compile(r"\w+", re.UNICODE)
def tok(s):                 return _w.findall(s.lower())

class BM25:
    def __init__(s, docs, k1=1.5, b=0.75):
        s.k1=k1; s.b=b; s.tf=[]; s.len=[len(d) for d in docs]; s.N=len(docs); s.avgdl=(sum(s.len)/s.N) if s.N else 0; df={}
        for d in docs:
            c={}
            for w in d: c[w]=c.get(w,0)+1
            s.tf.append(c)
            for w in c: df[w]=df.get(w,0)+1
        s.idf={w: math.log(1+(s.N-n+0.5)/(n+0.5)) for w,n in df.items()}
    def scores(s, q):
        out=np.zeros(s.N)
        for w in sorted(set(q)):      # fixed order + rounding: without them, exact ties flip with Python's hash seed
            idf=s.idf.get(w)
            if idf is None: continue
            for i in range(s.N):
                f=s.tf[i].get(w,0)
                if f: out[i]+=idf*(f*(s.k1+1))/(f+s.k1*(1-s.b+s.b*s.len[i]/s.avgdl))
        return np.round(out, 12)

def rank_of(sc, pos):       return int(np.where(np.argsort(-sc, kind="stable")==pos)[0][0])+1

def boot(vals, n=N_BOOT, seed=None):
    if not vals: return (float('nan'),)*3
    rng=random.Random(seed if seed is not None else boot_seed()); idx=list(range(len(vals)))
    d=sorted(np.mean([vals[rng.choice(idx)] for _ in idx]) for _ in range(n))
    return (float(np.mean(vals)), d[int(.025*n)], d[int(.975*n)])
def fmt(t):                 return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
def resid(e5s, bms):        return boot([a-b for a,b in zip(e5s, bms)])

_E5=[None]
def e5():
    if _E5[0] is None:
        from sentence_transformers import SentenceTransformer
        _E5[0]=SentenceTransformer(E5_LOC if os.path.isdir(E5_LOC) else "intfloat/multilingual-e5-small", device="cpu")
    return _E5[0]
def enc_q(t):               return e5().encode(["query: "+t], normalize_embeddings=True)[0]
def enc_p(ts, batch=64):    return e5().encode(["passage: "+t for t in ts], normalize_embeddings=True, batch_size=batch)

def facts(ds=None):
    rows = load(ds, "passages.jsonl")
    if not rows: raise SystemExit(f"{os.path.join(corpus_root(ds), 'passages.jsonl')} is missing. For MS MARCO, run: python scripts/fetch_msmarco.py")
    return [r["fact_id"] for r in rows]
