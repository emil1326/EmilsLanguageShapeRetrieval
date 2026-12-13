"""Audit analysis over per-fact records (hard corpus).
1. Reproduce reported numbers (sanity).
2. Scale-dependence: residual on ADDITIVE vs LOG-ODDS vs RELATIVE-HEADROOM scale,
   fact-level bootstrap CIs for each.
3. Per-note-author residuals (heterogeneity).
4. Informativeness stratification: e5 self-vs-human gap among facts where the human
   query is well-covered by the gold passage vs poorly covered.
5. BM25 zero-overlap tie artifact count.
"""
import json, re, math, random, os
import numpy as np

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
OUT = os.path.join(REPO, ".audit_tmp")
_w = re.compile(r"\w+", re.UNICODE)
def tok(s): return set(_w.findall(s.lower()))
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]

recs = jl(os.path.join(OUT, "records_hard.jsonl"))
R = {(r["note"], r["query"], r["fact"]): r for r in recs}
passages = jl(os.path.join(REPO, "corpus", "public", "passages.jsonl"))
fact_ids = [p["fact_id"] for p in passages]
MODELS = ["opus", "sonnet", "haiku"]
def hit(r, k): return 1 if r <= k else 0

# per-fact paired self/human hit rates (mean over model note-authors), K=1
def fact_pairs(metric, K=1):
    out = {}
    for f in fact_ids:
        xs = [hit(R[(A, A, f)][metric], K) for A in MODELS if (A, A, f) in R]
        ys = [hit(R[(A, "human", f)][metric], K) for A in MODELS if (A, "human", f) in R]
        if xs and ys: out[f] = (float(np.mean(xs)), float(np.mean(ys)))
    return out

e5p, bmp = fact_pairs("e5"), fact_pairs("bm25")
facts = [f for f in fact_ids if f in e5p and f in bmp]
print(f"n facts = {len(facts)}")

def rates(pairs, sel):
    return float(np.mean([pairs[f][0] for f in sel])), float(np.mean([pairs[f][1] for f in sel]))

def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))

def residuals(sel):
    e_s, e_h = rates(e5p, sel); b_s, b_h = rates(bmp, sel)
    add = (e_s - e_h) - (b_s - b_h)
    lo = (logit(e_s) - logit(e_h)) - (logit(b_s) - logit(b_h))
    # relative headroom: gap / (1 - human baseline)
    rh = (e_s - e_h) / (1 - e_h) - (b_s - b_h) / (1 - b_h) if e_h < 1 and b_h < 1 else float("nan")
    return add, lo, rh, (e_s, e_h, b_s, b_h)

add0, lo0, rh0, base = residuals(facts)
print(f"\npoint estimates (pooled over model note-authors):")
print(f"  e5  self {base[0]:.3f}  human {base[1]:.3f}  gap {base[0]-base[1]:+.3f}  (headroom used: {(base[0]-base[1])/(1-base[1]):.1%})")
print(f"  bm25 self {base[2]:.3f}  human {base[3]:.3f}  gap {base[2]-base[3]:+.3f}  (headroom used: {(base[2]-base[3])/(1-base[3]):.1%})")
print(f"  RESIDUAL additive        {add0:+.4f}")
print(f"  RESIDUAL log-odds        {lo0:+.4f}")
print(f"  RESIDUAL rel-headroom    {rh0:+.4f}")

rng = random.Random(20260707)
def boot(fn, n=10000):
    dist = []
    for _ in range(n):
        sel = [facts[rng.randrange(len(facts))] for _ in facts]
        dist.append(fn(sel))
    dist.sort()
    return dist[int(0.025 * n)], dist[int(0.975 * n)]

for name, idx in [("additive", 0), ("log-odds", 1), ("rel-headroom", 2)]:
    lo_ci, hi_ci = boot(lambda s, i=idx: residuals(s)[i])
    pt = (add0, lo0, rh0)[idx]
    print(f"  bootstrap 95% CI  {name:>12}: {pt:+.4f} [{lo_ci:+.4f}, {hi_ci:+.4f}]")

# per-note-author residuals (additive + log-odds)
print("\nper-note-author self-vs-human (K=1):")
for A in MODELS:
    fs = [f for f in fact_ids if (A, A, f) in R and (A, "human", f) in R]
    es = np.mean([hit(R[(A, A, f)]["e5"], 1) for f in fs]); eh = np.mean([hit(R[(A, "human", f)]["e5"], 1) for f in fs])
    bs = np.mean([hit(R[(A, A, f)]["bm25"], 1) for f in fs]); bh = np.mean([hit(R[(A, "human", f)]["bm25"], 1) for f in fs])
    print(f"  {A:>6}: e5 gap {es-eh:+.3f}  bm25 gap {bs-bh:+.3f}  add-resid {(es-eh)-(bs-bh):+.3f}  logodds-resid {(logit(es)-logit(eh))-(logit(bs)-logit(bh)):+.3f}")

# informativeness stratification
pas = {p["fact_id"]: p["passage"] for p in passages}
hq = {p["fact_id"]: p["query"] for p in passages}
cov = {f: (len(tok(hq[f]) & tok(pas[f])) / len(tok(hq[f])) if tok(hq[f]) else 0) for f in facts}
med = float(np.median(list(cov.values())))
hi_f = [f for f in facts if cov[f] >= med]; lo_f = [f for f in facts if cov[f] < med]
for lab, sel in [("high-coverage human queries", hi_f), ("low-coverage human queries", lo_f)]:
    e_s, e_h = rates(e5p, sel); b_s, b_h = rates(bmp, sel)
    print(f"\n  {lab} (n={len(sel)}, median split at {med:.2f}):")
    print(f"    e5 self {e_s:.3f} human {e_h:.3f} gap {e_s-e_h:+.3f} | bm25 gap {b_s-b_h:+.3f} | add-resid {(e_s-e_h)-(b_s-b_h):+.3f}")

# BM25 zero-overlap artifact: human query has NO token overlap with gold note but bm25 rank <= 5
notes = jl(os.path.join(REPO, "corpus", "public", "notes.jsonl"))
fid = {(r["fact_id"], r["author"]): r.get("keep", True) for r in jl(os.path.join(REPO, "results", "fidelity_public.jsonl"))}
ntext = {("human", p["fact_id"]): p["passage"] for p in passages}
for r in notes:
    if fid.get((r["fact_id"], r["author"]), True): ntext[(r["author"], r["fact_id"])] = r["text"]
art = 0; tot = 0
for (A, B, f), r in R.items():
    if B != "human": continue
    tot += 1
    if not (tok(hq[f]) & tok(ntext[(A, f)])) and r["bm25"] <= 5: art += 1
print(f"\nBM25 tie artifact (human query, zero overlap with gold note, yet bm25 rank<=5): {art}/{tot}")
