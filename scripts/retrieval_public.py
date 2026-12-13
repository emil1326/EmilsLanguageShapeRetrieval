"""Public-arm retrieval: REAL human queries (MS MARCO) vs human-written notes and
AI-rewritten notes of identical content.

The question, with real human data: does a real human query retrieve the HUMAN-written
note better than an AI-rewritten note of the SAME content, beyond lexical overlap?

Setup (self-distraction, per note-author A in {human, opus, sonnet, haiku}):
  corpus = A's notes for all facts (human = the gold passages; model = its rewrites).
  For each fact f, rank A's note for f under the REAL human query for f. e5 AND BM25.
Headline = (human-note advantage over model-notes on e5) - (same on BM25), the residual,
with fact-level bootstrap CIs. The gold passage was *selected* for the query, so it shares
vocabulary with it -> BM25 will show an advantage; only the e5 RESIDUAL is a shape claim.

Offline, CPU, zero downloads (e5 from the sibling cache).
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
PUB = os.path.join(REPO, "corpus", "public")
KS = [1, 5, 10, 20]; N_BOOT = 10000; BOOT_SEED = 20260704

def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
_word = re.compile(r"\w+", re.UNICODE)
def tok(s): return _word.findall(s.lower())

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

def rank_of(scores, pos): return int(np.where(np.argsort(-scores, kind="stable")==pos)[0][0])+1
def hit(rank, k): return 1 if rank<=k else 0

def boot_ci(vals, stat, n=N_BOOT, seed=BOOT_SEED):
    if not vals: return {"point": None, "lo": None, "hi": None, "n": 0}
    rng=random.Random(seed); idx=list(range(len(vals)))
    dist=sorted(stat([vals[rng.choice(idx)] for _ in idx]) for _ in range(n))
    return {"point": stat(vals), "lo": dist[int(0.025*n)], "hi": dist[int(0.975*n)], "n": len(vals)}

def fmt(ci): return "n/a" if not ci or ci["point"] is None else f"{ci['point']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] (n={ci['n']})"

# ---- load ----
passages = jl(os.path.join(PUB, "passages.jsonl"))                 # {fact_id, query, passage}
fact_ids = [p["fact_id"] for p in passages]
query_of = {p["fact_id"]: p["query"] for p in passages}
model_notes = jl(os.path.join(PUB, "notes.jsonl"))                 # {fact_id, author, condition, text}
fidelity = {(r["fact_id"], r["author"]): r.get("keep", True) for r in jl(os.path.join(REPO, "results", "fidelity_public.jsonl"))}
def kept(fid, a): return fidelity.get((fid, a), True)

# note-author -> {fact_id: text};  human = the gold passage
notes_by = {"human": {p["fact_id"]: p["passage"] for p in passages}}
for r in model_notes:
    a = r["author"]
    if kept(r["fact_id"], a):
        notes_by.setdefault(a, {})[r["fact_id"]] = r["text"]
authors = ["human"] + sorted(a for a in notes_by if a != "human")

def run(e5):
    # large shared distractor pool (human passages, NOT rewritten) -> realistic corpus,
    # identical across authors, so only the focus note's authorship varies.
    dist = jl(os.path.join(PUB, "distractors.jsonl"))
    dist_texts = [d["passage"] for d in dist]; dist_tok = [tok(t) for t in dist_texts]
    dist_emb = e5.encode(["passage: "+t for t in dist_texts], normalize_embeddings=True, batch_size=64) if dist_texts else np.zeros((0, 384))
    print(f"  distractor pool: {len(dist_texts)}")
    qtexts = sorted(set(query_of.values()))
    qemb = dict(zip(qtexts, e5.encode(["query: "+t for t in qtexts], normalize_embeddings=True, batch_size=64)))
    rec = {}   # (author, fact) -> {e5, bm25}
    for A in authors:
        A_facts = [f for f in fact_ids if f in notes_by[A]]
        if len(A_facts) < 2: continue
        focus = [notes_by[A][f] for f in A_facts]; pos = {f: i for i, f in enumerate(A_facts)}
        bm = BM25([tok(t) for t in focus] + dist_tok)           # gold at index pos[f]; distractors after
        focus_emb = e5.encode(["passage: "+t for t in focus], normalize_embeddings=True, batch_size=64)
        full_emb = np.vstack([focus_emb, dist_emb]) if len(dist_texts) else focus_emb
        for f in A_facts:
            q = query_of[f]
            rec[(A, f)] = {"e5": rank_of(full_emb @ qemb[q], pos[f]), "bm25": rank_of(bm.scores(tok(q)), pos[f])}
    return rec

def summarize(rec, K):
    models = [a for a in authors if a != "human"]
    # per-author HIT@K (human query -> author A's note)
    per_author = {A: float(np.mean([hit(rec[(A, f)]["e5"], K) for f in fact_ids if (A, f) in rec]))
                  for A in authors}
    # SHAPE: human-note vs mean model-note, paired per fact, e5 / bm25 / residual
    e5d, bmd = [], []
    for f in fact_ids:
        if (("human", f) in rec) and all((m, f) in rec for m in models):
            hh_e5 = hit(rec[("human", f)]["e5"], K); mm_e5 = np.mean([hit(rec[(m, f)]["e5"], K) for m in models])
            hh_bm = hit(rec[("human", f)]["bm25"], K); mm_bm = np.mean([hit(rec[(m, f)]["bm25"], K) for m in models])
            e5d.append(hh_e5 - mm_e5); bmd.append(hh_bm - mm_bm)
    resid = [(e, b) for e, b in zip(e5d, bmd)]
    return {"per_author_hit": per_author,
            "e5_human_adv": boot_ci(e5d, lambda v: np.mean(v)),
            "bm25_human_adv": boot_ci(bmd, lambda v: np.mean(v)),
            "residual": boot_ci(resid, lambda v: np.mean([a-b for a, b in v]))}

if __name__ == "__main__":
    if not model_notes:
        print("no model rewrites yet (corpus/public/notes.jsonl empty) — run assemble first."); raise SystemExit(0)
    print("loading e5-small (offline, cpu)...")
    from sentence_transformers import SentenceTransformer
    local = r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5 = SentenceTransformer(local if os.path.isdir(local) else "intfloat/multilingual-e5-small", device="cpu")
    rec = run(e5)
    print(f"\nnote-authors: {authors}   facts: {len(fact_ids)}")
    out = {}
    # MRR-based human-note advantage (uses full rank -> more headroom than HIT@1 near ceiling)
    models = [a for a in authors if a != "human"]
    e5rr, bmrr = [], []
    for f in fact_ids:
        if ("human", f) in rec and all((m, f) in rec for m in models):
            e5rr.append(1.0/rec[("human", f)]["e5"] - np.mean([1.0/rec[(m, f)]["e5"] for m in models]))
            bmrr.append(1.0/rec[("human", f)]["bm25"] - np.mean([1.0/rec[(m, f)]["bm25"] for m in models]))
    mrr = {"e5_human_adv": boot_ci(e5rr, np.mean), "bm25_human_adv": boot_ci(bmrr, np.mean),
           "residual": boot_ci(list(zip(e5rr, bmrr)), lambda v: np.mean([a-b for a, b in v]))}
    out["mrr"] = mrr
    print(f"\n=== MRR (rank-based, full headroom) ===")
    print(f"  human-note advantage:  e5 {fmt(mrr['e5_human_adv'])}   bm25 {fmt(mrr['bm25_human_adv'])}")
    print(f"                         RESIDUAL {fmt(mrr['residual'])}")
    for K in (1, 5, 10):
        s = summarize(rec, K); out[f"hit@{K}"] = s
        print(f"\n=== HIT@{K} ===")
        print("  human query -> each author's note (self-distraction HIT):")
        for A in authors: print(f"      {A:>7}: {s['per_author_hit'][A]:.3f}")
        print(f"  HUMAN-note advantage over AI-notes (same content):")
        print(f"      e5   {fmt(s['e5_human_adv'])}")
        print(f"      bm25 {fmt(s['bm25_human_adv'])}")
        print(f"      RESIDUAL {fmt(s['residual'])}   <- human-shape alignment beyond lexical")
    os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(REPO, "results", "retrieval_public.json"), "w"), indent=2, default=str)
    print("\nsaved -> results/retrieval_public.json")
