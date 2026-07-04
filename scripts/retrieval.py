"""Corrected retrieval evaluation (supersedes scripts/pilot_retrieval.py).

Implements the method corrections from docs/decisions/0002:
  - SELF-DISTRACTION corpus: a query for fact f must find note-author A's note for f
    among A's OWN notes for every other fact. No external vault pool -> no
    contamination, no language mismatch (same author/condition/language by construction).
  - Two retrievers, e5 (semantic) AND BM25 (pure lexical). The only defensible
    "shape" claim is the RESIDUAL = e5 author-effect - BM25 author-effect.
  - Per-fact 0/1 hits stored; paired bootstrap CIs resampled OVER FACTS.
  - Matched comparisons only (self vs other computed on the same fact set).
  - Query length recorded (informativeness covariate).
  - Runs per condition (default, custom-lang) independently.

Reads the full-run schema:
  corpus/skeletons.jsonl : {fact_id, source_file, cluster, recaller, fact, detail}
  corpus/notes.jsonl     : {fact_id, author, model_id, condition, text}
  corpus/queries.jsonl   : {fact_id, author, model_id, condition, text}   (model queries)
  corpus/human_queries.jsonl : {fact_id, variant, text}                   (variant: recall|prompt)
  results/fidelity.jsonl (optional) : {fact_id, author, condition, keep}  (drop keep==False)

Offline, CPU, zero downloads (e5 from the sibling repo's cache).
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
    """Okapi BM25 over a fixed corpus of documents (list of token lists)."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs; self.k1 = k1; self.b = b
        self.N = len(docs)
        self.len = [len(d) for d in docs]
        self.avgdl = (sum(self.len) / self.N) if self.N else 0.0
        df = {}
        for d in docs:
            for w in set(d): df[w] = df.get(w, 0) + 1
        # idf with +1 smoothing (always positive)
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = []
        for d in docs:
            c = {}
            for w in d: c[w] = c.get(w, 0) + 1
            self.tf.append(c)
    def scores(self, q_tokens):
        s = np.zeros(self.N)
        for w in q_tokens:
            idf = self.idf.get(w)
            if idf is None: continue
            for i in range(self.N):
                f = self.tf[i].get(w, 0)
                if not f: continue
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
                s[i] += idf * (f * (self.k1 + 1)) / denom
        return s

# ---------------------------------------------------------------- e5
def load_e5():
    from sentence_transformers import SentenceTransformer
    local = r"F:\vsCode\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
    m = SentenceTransformer(local if os.path.isdir(local) else "intfloat/multilingual-e5-small", device="cpu")
    return m

def rank_of(scores, pos):
    # 1-based rank of the gold document (index `pos`) under descending scores
    order = np.argsort(-scores, kind="stable")
    return int(np.where(order == pos)[0][0]) + 1

# ---------------------------------------------------------------- load corpus
skeletons = jl(os.path.join(CORPUS, "skeletons.jsonl"))
fact_ids = [s["fact_id"] for s in skeletons]
recaller = {s["fact_id"]: s.get("recaller", "both") for s in skeletons}
notes = jl(os.path.join(CORPUS, "notes.jsonl"))
mqs = jl(os.path.join(CORPUS, "queries.jsonl"))
hqs = jl(os.path.join(CORPUS, "human_queries.jsonl"))

fidelity = {(r["fact_id"], r["author"], r.get("condition", "default")): r.get("keep", True)
            for r in jl(os.path.join(REPO, "results", "fidelity.jsonl"))}
def kept(fid, author, cond):
    return fidelity.get((fid, author, cond), True)

conditions = sorted({n.get("condition", "default") for n in notes}) or ["default"]
authors = sorted({n["author"] for n in notes})

def boot_ci(per_fact_pairs, stat, n=N_BOOT, seed=BOOT_SEED):
    """per_fact_pairs: list of tuples; stat(sample)->float. Returns (point, lo, hi)."""
    if not per_fact_pairs: return (float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    idx = list(range(len(per_fact_pairs)))
    point = stat(per_fact_pairs)
    dist = []
    for _ in range(n):
        samp = [per_fact_pairs[rng.choice(idx)] for _ in idx]
        dist.append(stat(samp))
    dist.sort()
    lo = dist[int(0.025 * n)]; hi = dist[int(0.975 * n)]
    return (point, lo, hi)

def hit_at(rank, k): return 1 if rank <= k else 0

# ---------------------------------------------------------------- evaluate one condition
def run_condition(cond, e5, K=1):
    """For note-author A (this condition), corpus = A's notes for all facts A covers.
    Returns per-fact hit records for self / other-model / human, for e5 and bm25."""
    notes_by = {a: {n["fact_id"]: n for n in notes
                    if n["author"] == a and n.get("condition", "default") == cond and kept(n["fact_id"], a, cond)}
                for a in authors}
    mq_by = {a: {q["fact_id"]: q for q in mqs
                 if q["author"] == a and q.get("condition", "default") == cond}
             for a in authors}
    hq_by = {}  # fact -> {variant: text}
    for q in hqs:
        hq_by.setdefault(q["fact_id"], {})[q["variant"]] = q["text"]

    records = []  # dict per (note_author A, query_source, fact) with e5_rank, bm25_rank, qlen
    for A in authors:
        A_facts = [f for f in fact_ids if f in notes_by[A]]
        if len(A_facts) < 2: continue
        docs_text = [notes_by[A][f]["text"] for f in A_facts]
        pos_of = {f: i for i, f in enumerate(A_facts)}
        # build retrievers over A's own notes (the self-distraction corpus)
        bm25 = BM25([tok(t) for t in docs_text])
        doc_emb = e5.encode(["passage: " + t for t in docs_text], normalize_embeddings=True, batch_size=32)

        def eval_query(qsrc, fid, text):
            if fid not in pos_of: return
            qe = e5.encode(["query: " + text], normalize_embeddings=True)[0]
            e5_rank = rank_of(doc_emb @ qe, pos_of[fid])
            bm25_rank = rank_of(bm25.scores(tok(text)), pos_of[fid])
            records.append({"cond": cond, "note_author": A, "qsrc": qsrc, "fact": fid,
                            "e5_rank": e5_rank, "bm25_rank": bm25_rank, "qlen": len(tok(text))})

        for B in authors:                       # model queries (diagonal when B==A)
            for f in A_facts:
                qq = mq_by[B].get(f)
                if qq: eval_query(f"model:{B}", f, qq["text"])
        for f in A_facts:                        # human queries (query-shape probe)
            for variant, text in hq_by.get(f, {}).items():
                eval_query(f"human:{variant}", f, text)
    return records

# ---------------------------------------------------------------- aggregate + report
def summarize(records, K=1):
    """Self vs other-model gap for e5 and bm25, plus the residual, with bootstrap CIs.
    Resampling unit = fact."""
    facts = sorted({r["fact"] for r in records})
    # index: (note_author, qsrc, fact) -> rank dict
    idx = {(r["note_author"], r["qsrc"], r["fact"]): r for r in records}
    note_authors = sorted({r["note_author"] for r in records})

    def per_fact_selfother(metric):  # metric: 'e5_rank' or 'bm25_rank'
        """For each fact: (self_hit, other_hit) averaged over note-authors that have both."""
        out = []
        for f in facts:
            selfs, others = [], []
            for A in note_authors:
                s = idx.get((A, f"model:{A}", f))
                if s: selfs.append(hit_at(s[metric], K))
                ov = [idx[(A, f"model:{B}", f)][metric] for B in note_authors
                      if B != A and (A, f"model:{B}", f) in idx]
                if ov: others.append(np.mean([hit_at(r, K) for r in ov]))
            if selfs and others:
                out.append((np.mean(selfs), np.mean(others)))
        return out

    e5_pairs = per_fact_selfother("e5_rank")
    bm_pairs = per_fact_selfother("bm25_rank")
    gap = lambda pairs: (np.mean([a for a, b in pairs]) - np.mean([b for a, b in pairs])) if pairs else float("nan")
    e5_gap = boot_ci(e5_pairs, gap)
    bm_gap = boot_ci(bm_pairs, gap)

    # residual: pair facts present in both (same fact set); resample facts jointly
    common = []
    e5map = {}; bmmap = {}
    # rebuild keyed by fact for residual (need matched fact ids)
    def keyed(metric):
        d = {}
        for f in facts:
            selfs, others = [], []
            for A in note_authors:
                s = idx.get((A, f"model:{A}", f))
                if s: selfs.append(hit_at(s[metric], K))
                ov = [idx[(A, f"model:{B}", f)][metric] for B in note_authors
                      if B != A and (A, f"model:{B}", f) in idx]
                if ov: others.append(np.mean([hit_at(r, K) for r in ov]))
            if selfs and others: d[f] = (np.mean(selfs), np.mean(others))
        return d
    e5k, bmk = keyed("e5_rank"), keyed("bm25_rank")
    res_pairs = [((e5k[f][0]-e5k[f][1]), (bmk[f][0]-bmk[f][1])) for f in facts if f in e5k and f in bmk]
    residual = boot_ci(res_pairs, lambda p: np.mean([a-b for a, b in p]))

    # human rows (query-shape probe), e5 HIT@K, matched to model-self on same facts
    def human_vs_selfmodel(metric, variant):
        hh, ss = [], []
        for f in facts:
            hv = [idx[(A, f"human:{variant}", f)][metric] for A in note_authors if (A, f"human:{variant}", f) in idx]
            sv = [idx[(A, f"model:{A}", f)][metric] for A in note_authors if (A, f"model:{A}", f) in idx]
            if hv and sv:
                hh.append(np.mean([hit_at(r, K) for r in hv])); ss.append(np.mean([hit_at(r, K) for r in sv]))
        return list(zip(ss, hh))
    return {"K": K, "n_facts_selfother": len(e5_pairs),
            "e5_self": float(np.mean([a for a, b in e5_pairs])) if e5_pairs else None,
            "e5_other": float(np.mean([b for a, b in e5_pairs])) if e5_pairs else None,
            "e5_gap": e5_gap, "bm25_gap": bm_gap, "residual_e5_minus_bm25": residual,
            "human_recall_vs_self": boot_ci(human_vs_selfmodel("e5_rank", "recall"), lambda p: np.mean([b-a for a, b in p])),
            "human_prompt_vs_self": boot_ci(human_vs_selfmodel("e5_rank", "prompt"), lambda p: np.mean([b-a for a, b in p]))}

def fmt(ci): return f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"

if __name__ == "__main__":
    if not notes:
        print("no corpus yet (corpus/notes.jsonl empty) — this is the ready-to-run Phase-E script.")
        raise SystemExit(0)
    print("loading e5-small (offline, cpu)...")
    e5 = load_e5()
    allrec = []
    summary = {}
    for cond in conditions:
        recs = run_condition(cond, e5)
        allrec += recs
        for K in KS:
            s = summarize(recs, K)
            summary[f"{cond}|hit@{K}"] = s
        print(f"\n=== condition={cond}  (facts w/ self&other = {summary[f'{cond}|hit@1']['n_facts_selfother']}) ===")
        for K in (1, 10):
            s = summary[f"{cond}|hit@{K}"]
            print(f"  HIT@{K}: self={s['e5_self']:.3f} other={s['e5_other']:.3f}")
            print(f"          e5 gap      {fmt(s['e5_gap'])}")
            print(f"          bm25 gap    {fmt(s['bm25_gap'])}")
            print(f"          RESIDUAL    {fmt(s['residual_e5_minus_bm25'])}   <- the shape claim")
            print(f"          human-recall deficit vs self  {fmt(s['human_recall_vs_self'])}")
            print(f"          human-prompt deficit vs self  {fmt(s['human_prompt_vs_self'])}")
    os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
    with open(os.path.join(REPO, "results", "retrieval_records.jsonl"), "w", encoding="utf-8") as fh:
        for r in allrec: fh.write(json.dumps(r) + "\n")
    json.dump(summary, open(os.path.join(REPO, "results", "retrieval_summary.json"), "w"), indent=2, default=str)
    print("\nsaved -> results/retrieval_records.jsonl (per-fact hits) + retrieval_summary.json")
