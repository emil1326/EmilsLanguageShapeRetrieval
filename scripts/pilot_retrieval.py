"""Pilot retrieval smoke test (Phase 2).

Uses the fixed retriever e5-small (loaded from the sibling repo's HF cache, offline,
CPU) to check: (a) is the task at ceiling? and (b) does a note-author retrieve its
own queries better than other authors' / the human's? Zero downloads, zero GPU.
"""
import os, json, glob, re, random
# --- use the already-cached e5-small; never download ---
os.environ.setdefault("HF_HOME", r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
from sentence_transformers import SentenceTransformer

REPO = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval"
PILOT = os.path.join(REPO, "corpus", "pilot")
VAULT = r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\corpus\vault"
KS = [1, 4, 6, 10]
N_DISTRACT = 150

def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]

skeletons = jl(os.path.join(PILOT, "skeletons.jsonl"))
fact_ids = [s["fact_id"] for s in skeletons]
notes = jl(os.path.join(PILOT, "notes.jsonl"))            # default condition
mqs = jl(os.path.join(PILOT, "model_queries.jsonl"))
hqs = jl(os.path.join(PILOT, "human_queries.jsonl"))

def note_text(n): return f"{n['title']}. {n['summary']} {n['body']}"

# distractor pool: real vault notes (semantically adjacent, hard). exclude any whose
# slug obviously matches a pilot fact; sample the rest.
def parse_md(fp):
    t = open(fp, encoding="utf-8").read()
    ti = re.search(r"^title:\s*(.+)$", t, re.M)
    su = re.search(r"^summary:\s*(.+)$", t, re.M)
    parts = t.split("---")
    body = "---".join(parts[2:]).strip() if len(parts) >= 3 else t
    return f"{(ti.group(1) if ti else '').strip()}. {(su.group(1) if su else '').strip()} {body}".strip()

vault = sorted(glob.glob(os.path.join(VAULT, "*.md")))
random.seed(42)
distract = [{"id": f"D::{os.path.basename(f)}", "text": parse_md(f)}
            for f in random.sample(vault, min(N_DISTRACT, len(vault)))]

print(f"loading e5-small (offline, cpu)... facts={len(fact_ids)} distractors={len(distract)}")
# full model (with weights) is cached under the sibling's sentence-transformers 'sbert' tree
E5_LOCAL = r"G:\CodeRepos\VSCode\Perso\EmilsRecallIndexModelTest\.cache\huggingface\sbert\models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3"
model = SentenceTransformer(E5_LOCAL if os.path.isdir(E5_LOCAL) else "intfloat/multilingual-e5-small", device="cpu")
enc_p = lambda ts: model.encode(["passage: " + t for t in ts], normalize_embeddings=True, batch_size=32)
enc_q = lambda ts: model.encode(["query: " + t for t in ts], normalize_embeddings=True, batch_size=32)

authors = ["opus", "sonnet", "haiku"]
notes_by = {a: {n["fact_id"]: n for n in notes if n["author"] == a} for a in authors}

# queries: model (per author) + human (per variant)
qrows = [("model:" + q["author"], q["fact_id"], q["text"]) for q in mqs] + \
        [("human-" + q["variant"], q["fact_id"], q["text"]) for q in hqs]
qauthors = sorted(set(qa for qa, _, _ in qrows))
Qemb = dict(zip([(qa, f) for qa, f, _ in qrows], enc_q([t for _, _, t in qrows])))

Demb = enc_p([d["text"] for d in distract])

matrix = {}
for A in authors:
    A_fids = [f for f in fact_ids if f in notes_by[A]]
    A_emb = enc_p([note_text(notes_by[A][f]) for f in A_fids])
    corpus = np.vstack([A_emb, Demb])
    for qa in qauthors:
        hit = {k: [] for k in KS}; rr = []
        for pos, f in enumerate(A_fids):
            if (qa, f) not in Qemb: continue      # human doesn't cover recaller:agent facts
            sims = corpus @ Qemb[(qa, f)]
            rank = int(np.where(np.argsort(-sims) == pos)[0][0]) + 1
            for k in KS: hit[k].append(1 if rank <= k else 0)
            rr.append(1.0 / rank)
        if rr:
            matrix[(A, qa)] = {"n": len(rr), "mrr": float(np.mean(rr)),
                               **{k: float(np.mean(hit[k])) for k in KS}}

# ---- report ----
def cell(A, qa, k=1):
    m = matrix.get((A, qa)); return f"{m[k]:.2f}" if m else "  - "
print("\nHIT@1 matrix   (rows = note-author, cols = query-author)")
cols = ["model:opus","model:sonnet","model:haiku","human-recall","human-prompt"]
print("            " + "  ".join(f"{c:>13}" for c in cols))
for A in authors:
    print(f"  {A:>8}  " + "  ".join(f"{cell(A,c):>13}" for c in cols))

print("\nDiagonal vs off-diagonal vs human (HIT@1 / HIT@6 / MRR):")
for A in authors:
    diag = matrix.get((A, "model:" + A))
    off = [matrix[(A, "model:" + B)] for B in authors if B != A and (A, "model:" + B) in matrix]
    hr = matrix.get((A, "human-recall")); hp = matrix.get((A, "human-prompt"))
    def fmt(m): return f"{m[1]:.2f}/{m[6]:.2f}/{m['mrr']:.2f}" if m else "n/a"
    offavg = None
    if off: offavg = {1: np.mean([o[1] for o in off]), 6: np.mean([o[6] for o in off]), "mrr": np.mean([o["mrr"] for o in off])}
    print(f"  note={A:>7}  self={fmt(diag)}  other-model={fmt(offavg)}  human-recall={fmt(hr)}  human-prompt={fmt(hp)}")

# overall diagonal gap (self vs other-model), HIT@1
selfs = [matrix[(A, "model:" + A)][1] for A in authors if (A, "model:" + A) in matrix]
others = [matrix[(A, "model:" + B)][1] for A in authors for B in authors if B != A and (A, "model:" + B) in matrix]
print(f"\nSELF vs OTHER-MODEL  HIT@1:  self={np.mean(selfs):.3f}  other={np.mean(others):.3f}  gap={np.mean(selfs)-np.mean(others):+.3f}")
hrs = [matrix[(A,"human-recall")][1] for A in authors if (A,"human-recall") in matrix]
hps = [matrix[(A,"human-prompt")][1] for A in authors if (A,"human-prompt") in matrix]
print(f"HUMAN queries HIT@1: recall={np.mean(hrs):.3f}  prompt={np.mean(hps):.3f}   (vs model self {np.mean(selfs):.3f})")

os.makedirs(os.path.join(REPO, "results", "pilot"), exist_ok=True)
out = {f"{A}|{qa}": m for (A, qa), m in matrix.items()}
json.dump({"n_distractors": len(distract), "matrix": out}, open(os.path.join(REPO,"results","pilot","smoke.json"),"w"), indent=2)
print("\nsaved -> results/pilot/smoke.json")
