"""Corrected retrieval evaluation (supersedes scripts/pilot_retrieval.py).

Method corrections from docs/decisions/0002 + the design review:
  - SELF-DISTRACTION corpus: a query for fact f must find note-author A's note for f
    among A's OWN notes for every other fact (same author/condition/language) -> no
    contamination, no language mismatch.
  - Two retrievers, e5 (semantic) AND BM25 (lexical). Every "shape"/"alignment" claim
    is the RESIDUAL = e5 effect - BM25 effect, with a bootstrap CI.
  - One record table (note_author, condition, query_source, fact) -> {e5_rank, bm25_rank},
    then all comparisons are computed from it:
       (A) MODEL SHAPE within a condition: self vs other-model, residual.
       (B) CUSTOM-LANG ALIGNMENT (cross-condition, matched): does a human query retrieve
           the author's custom-lang note better than its default note? residual over BM25.
       (C) HUMAN deficit vs model-self within a condition.
  - Query embeddings precomputed once (queries are shared across note-author corpora).
  - Diagnostic: inter-author QUERY DIVERGENCE (are model queries even carrying author
    shape, or collapsing to generic phrasing -> a null "by construction").
  - Per-fact 0/1 hits stored; paired bootstrap CIs resampled OVER FACTS.

Schema:
  corpus/skeletons.jsonl : {fact_id, source_file, cluster, recaller, fact, detail}
  corpus/notes.jsonl     : {fact_id, author, model_id, condition, text}
  corpus/queries.jsonl   : {fact_id, author, model_id, condition, text}   (model queries)
  corpus/human_queries.jsonl : {fact_id, variant, text}                   (variant: recall|prompt)
  results/fidelity.jsonl (optional) : {fact_id, author, condition, keep}  (drop keep==False)

Offline, CPU, zero downloads.
"""
import os, json, re, math, random
os.environ.setdefault("HF_HOME", r"F:\vsCode\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np

REPO = r"F:\vsCode\EmilsExperiments\EmilsLanguageShapeRetrieval"
CORPUS = os.path.join(REPO, "corpus")
KS = [1, 5, 10, 20]
N_BOOT = 10000
BOOT_SEED = 20260704

def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

# ---------------------------------------------------------------- BM25 (inline, no deps)
_word = re.compile(r"\w+", re.UNICODE)
def tok(s): return _word.findall(s.lower())

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = []; self.len = [len(d) for d in docs]; self.N = len(docs)
        self.avgdl = (sum(self.len) / self.N) if self.N else 0.0
        df = {}
        for d in docs:
            c = {}
            for w in d: c[w] = c.get(w, 0) + 1
            self.tf.append(c)
            for w in c: df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    def scores(self, q_tokens):
        s = np.zeros(self.N)
        for w in set(q_tokens):
            idf = self.idf.get(w)
            if idf is None: continue
            for i in range(self.N):
                f = self.tf[i].get(w, 0)
                if not f: continue
                s[i] += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl))
        return s
    k1 = 1.5; b = 0.75

def rank_of(scores, pos):
    return int(np.where(np.argsort(-scores, kind="stable") == pos)[0][0]) + 1

def hit(rank, k): return 1 if rank <= k else 0

def boot_ci(pairs, stat, n=N_BOOT, seed=BOOT_SEED):
    """pairs: list of per-fact tuples; stat(list)->float. Percentile CI, resample facts."""
    if not pairs: return {"point": None, "lo": None, "hi": None, "n": 0}
    rng = random.Random(seed); idx = list(range(len(pairs)))
    dist = sorted(stat([pairs[rng.choice(idx)] for _ in idx]) for _ in range(n))
    return {"point": stat(pairs), "lo": dist[int(0.025 * n)], "hi": dist[int(0.975 * n)], "n": len(pairs)}

# ---------------------------------------------------------------- load
skeletons = jl(os.path.join(CORPUS, "skeletons.jsonl"))
fact_ids = [s["fact_id"] for s in skeletons]
notes = jl(os.path.join(CORPUS, "notes.jsonl"))
mqs = jl(os.path.join(CORPUS, "queries.jsonl"))
hqs = jl(os.path.join(CORPUS, "human_queries.jsonl"))
fidelity = {(r["fact_id"], r["author"], r.get("condition", "default")): r.get("keep", True)
            for r in jl(os.path.join(REPO, "results", "fidelity.jsonl"))}
def kept(fid, a, c): return fidelity.get((fid, a, c), True)

authors = sorted({n["author"] for n in notes})
conditions = sorted({n.get("condition", "default") for n in notes}) or ["default"]

def build_records(e5):
    """Record table keyed (note_author, condition, qsrc, fact) -> ranks. qsrc examples:
    'model:opus' (same-condition model query), 'human:recall', 'human:prompt'."""
    # precompute query embeddings once (unique text -> emb)
    q_texts = sorted({q["text"] for q in mqs} | {q["text"] for q in hqs})
    qemb = dict(zip(q_texts, e5.encode(["query: " + t for t in q_texts],
                                       normalize_embeddings=True, batch_size=64))) if q_texts else {}
    # model queries indexed by (author, condition, fact); human by (variant, fact)
    mq = {(q["author"], q.get("condition", "default"), q["fact_id"]): q["text"] for q in mqs}
    hq = {}
    for q in hqs: hq.setdefault(q["fact_id"], {})[q["variant"]] = q["text"]

    records = {}
    for C in conditions:
        notes_by = {a: {n["fact_id"]: n["text"] for n in notes
                        if n["author"] == a and n.get("condition", "default") == C and kept(n["fact_id"], a, C)}
                    for a in authors}
        for A in authors:
            A_facts = [f for f in fact_ids if f in notes_by[A]]
            if len(A_facts) < 2: continue
            docs = [notes_by[A][f] for f in A_facts]
            pos = {f: i for i, f in enumerate(A_facts)}
            bm = BM25([tok(t) for t in docs])
            demb = e5.encode(["passage: " + t for t in docs], normalize_embeddings=True, batch_size=64)
            def put(qsrc, f, text):
                if text is None or f not in pos: return
                e5r = rank_of(demb @ qemb[text], pos[f])
                bmr = rank_of(bm.scores(tok(text)), pos[f])
                records[(A, C, qsrc, f)] = {"e5": e5r, "bm25": bmr, "qlen": len(tok(text))}
            for B in authors:                       # same-condition model queries
                for f in A_facts: put(f"model:{B}", f, mq.get((B, C, f)))
            for f in A_facts:                        # human queries (condition-agnostic)
                for v, text in hq.get(f, {}).items(): put(f"human:{v}", f, text)
    return records, qemb

# ---------------------------------------------------------------- analyses
def gap_ci(per_fact, K):
    """per_fact: list of (self_hit_list_over_ranks, other_hit_list). Uses e5/bm25 dicts upstream."""
    return None  # placeholder, analyses build their own pairs

def analyze_model_shape(records, C, K):
    """(A) self vs other-model within condition C; e5 gap, bm25 gap, residual."""
    na = sorted({a for (a, c, q, f) in records if c == C})
    facts = sorted({f for (a, c, q, f) in records if c == C})
    def pairs(metric):
        out = []
        for f in facts:
            selfs, others = [], []
            for A in na:
                s = records.get((A, C, f"model:{A}", f))
                if s: selfs.append(hit(s[metric], K))
                ov = [records[(A, C, f"model:{B}", f)][metric] for B in na
                      if B != A and (A, C, f"model:{B}", f) in records]
                if ov: others.append(np.mean([hit(r, K) for r in ov]))
            if selfs and others: out.append((np.mean(selfs), np.mean(others)))
        return out
    e5p, bmp = pairs("e5"), pairs("bm25")
    g = lambda p: np.mean([a - b for a, b in p]) if p else float("nan")
    # residual on matched facts
    def keyed(metric):
        d = {}
        for f in facts:
            selfs, others = [], []
            for A in na:
                s = records.get((A, C, f"model:{A}", f))
                if s: selfs.append(hit(s[metric], K))
                ov = [records[(A, C, f"model:{B}", f)][metric] for B in na
                      if B != A and (A, C, f"model:{B}", f) in records]
                if ov: others.append(np.mean([hit(r, K) for r in ov]))
            if selfs and others: d[f] = np.mean(selfs) - np.mean(others)
        return d
    e5k, bmk = keyed("e5"), keyed("bm25")
    resp = [(e5k[f], bmk[f]) for f in facts if f in e5k and f in bmk]
    return {
        "self": float(np.mean([a for a, b in e5p])) if e5p else None,
        "other": float(np.mean([b for a, b in e5p])) if e5p else None,
        "e5_gap": boot_ci(e5p, g), "bm25_gap": boot_ci(bmp, g),
        "residual": boot_ci(resp, lambda p: np.mean([a - b for a, b in p])),
    }

def analyze_customlang_alignment(records, K, base="default", styled="custom-lang"):
    """(B) does a human query retrieve the author's STYLED note better than its DEFAULT note?
    matched per (author, fact), residual over BM25."""
    if styled not in conditions: return None
    na = sorted(authors)
    facts = sorted(fact_ids)
    out = {}
    for variant in ("recall", "prompt"):
        def pairs(metric):
            res = []
            for f in facts:
                deltas = []
                for A in na:
                    d = records.get((A, base, f"human:{variant}", f))
                    s = records.get((A, styled, f"human:{variant}", f))
                    if d and s: deltas.append(hit(s[metric], K) - hit(d[metric], K))
                if deltas: res.append(np.mean(deltas))
            return res
        e5p, bmp = pairs("e5"), pairs("bm25")
        # residual matched per fact
        def keyed(metric):
            dd = {}
            for f in facts:
                deltas = []
                for A in na:
                    d = records.get((A, base, f"human:{variant}", f))
                    s = records.get((A, styled, f"human:{variant}", f))
                    if d and s: deltas.append(hit(s[metric], K) - hit(d[metric], K))
                if deltas: dd[f] = np.mean(deltas)
            return dd
        e5k, bmk = keyed("e5"), keyed("bm25")
        resp = [(e5k[f], bmk[f]) for f in facts if f in e5k and f in bmk]
        out[variant] = {
            "e5_alignment": boot_ci(e5p, lambda p: np.mean(p)),
            "bm25_alignment": boot_ci(bmp, lambda p: np.mean(p)),
            "residual": boot_ci(resp, lambda p: np.mean([a - b for a, b in p])),
        }
    return out

def query_divergence(e5):
    """(C diagnostic) mean pairwise similarity of different authors' model queries for the
    same fact (default condition). ~1.0 => queries collapse to generic (null by construction)."""
    by_fact = {}
    for q in mqs:
        if q.get("condition", "default") != "default": continue
        by_fact.setdefault(q["fact_id"], {})[q["author"]] = q["text"]
    e5cos, jac, n = [], [], 0
    for f, d in by_fact.items():
        auth = sorted(d);
        if len(auth) < 2: continue
        emb = e5.encode(["query: " + d[a] for a in auth], normalize_embeddings=True)
        toks = [set(tok(d[a])) for a in auth]
        for i in range(len(auth)):
            for j in range(i + 1, len(auth)):
                e5cos.append(float(emb[i] @ emb[j]))
                u = toks[i] | toks[j]; jac.append(len(toks[i] & toks[j]) / len(u) if u else 0.0)
        n += 1
    return {"n_facts": n, "mean_e5_cos": float(np.mean(e5cos)) if e5cos else None,
            "mean_jaccard": float(np.mean(jac)) if jac else None}

def fmt(ci): return "n/a" if not ci or ci["point"] is None else f"{ci['point']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] (n={ci['n']})"

if __name__ == "__main__":
    if not notes:
        print("no corpus yet (corpus/notes.jsonl empty) — Phase-E script is ready to run."); raise SystemExit(0)
    print("loading e5-small (offline, cpu)...")
    from sentence_transformers import SentenceTransformer
    local = r"F:\vsCode\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    e5 = SentenceTransformer(local if os.path.isdir(local) else "intfloat/multilingual-e5-small", device="cpu")

    records, _ = build_records(e5)
    summary = {"authors": authors, "conditions": conditions, "n_facts": len(fact_ids)}

    print("\n--- (C) query divergence diagnostic (default model queries) ---")
    qd = query_divergence(e5); summary["query_divergence"] = qd
    print(f"  facts={qd['n_facts']}  mean e5 cos between authors' queries={qd['mean_e5_cos']}  "
          f"mean jaccard={qd['mean_jaccard']}   (near 1.0 / high => queries carry little author shape)")

    for C in conditions:
        print(f"\n=== (A) MODEL SHAPE  condition={C} ===")
        for K in (1, 10):
            a = analyze_model_shape(records, C, K)
            summary[f"model_shape|{C}|hit@{K}"] = a
            if a["self"] is not None:
                print(f"  HIT@{K}: self={a['self']:.3f} other={a['other']:.3f}")
                print(f"          e5 gap   {fmt(a['e5_gap'])}")
                print(f"          bm25 gap {fmt(a['bm25_gap'])}")
                print(f"          RESIDUAL {fmt(a['residual'])}   <- the shape claim")

    if "custom-lang" in conditions:
        print(f"\n=== (B) CUSTOM-LANG ALIGNMENT (human query: default-note vs custom-lang-note) ===")
        for K in (1, 10):
            al = analyze_customlang_alignment(records, K)
            summary[f"customlang_alignment|hit@{K}"] = al
            if al:
                for v in ("recall", "prompt"):
                    print(f"  HIT@{K} [{v}]: e5 align {fmt(al[v]['e5_alignment'])}  "
                          f"bm25 align {fmt(al[v]['bm25_alignment'])}")
                    print(f"                RESIDUAL {fmt(al[v]['residual'])}   <- alignment beyond lexical")

    os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
    with open(os.path.join(REPO, "results", "retrieval_records.jsonl"), "w", encoding="utf-8") as fh:
        for (A, C, q, f), r in records.items():
            fh.write(json.dumps({"note_author": A, "condition": C, "qsrc": q, "fact": f, **r}) + "\n")
    json.dump(summary, open(os.path.join(REPO, "results", "retrieval_summary.json"), "w"), indent=2, default=str)
    print("\nsaved -> results/retrieval_records.jsonl + retrieval_summary.json")
