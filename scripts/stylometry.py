"""Stylometric divergence — is the within-Claude null an artifact of harness normalization?

Independent-of-e5 surface features (function-word rates, sentence length, punctuation,
type-token ratio, contraction/caps rates). We compare how far apart authors' notes sit
in STYLE for the SAME content:
  - within-Claude default  (opus vs sonnet vs haiku, natural voice)
  - within-local default   (llama vs qwen vs gemma)
  - one Claude model across its own tones (how far a single model CAN move when asked)
  - cross-family
If within-Claude-default << within-local-default and << a single model's tone spread,
the Claude natural voices are unusually clustered — consistent with (but not proof of)
harness normalization. CPU, no embedder.
"""
import os, json, re
import numpy as np
PUB=r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\corpus\public"
def jl(p): return [json.loads(l) for l in open(os.path.join(PUB,p),encoding="utf-8")] if os.path.exists(os.path.join(PUB,p)) else []
_wre=re.compile(r"[A-Za-zÀ-ÿ']+")
def words(s): return _wre.findall(s.lower())
FUNC=("the a an and or but of to in on at for with as is are was were be been am i you he she it we they "
      "this that these those my your his her our their not no so if then than out up down about over "
      "just very really actually well like yeah pis genre tsu ben").split()
def feats(t):
    w=words(t); n=len(w) or 1
    sents=[s for s in re.split(r"[.!?]+",t) if s.strip()] or [t]
    caps=sum(1 for c in t if c.isupper()); dig=sum(1 for c in t if c.isdigit())
    v=[len(w)/len(sents),                      # words/sentence
       len(set(w))/n,                          # type-token ratio
       sum(t.count(c) for c in ",;:")/n,       # soft punctuation
       (t.count("-")+t.count("—"))/n,          # dashes
       t.count("$")/n, dig/max(len(t),1), caps/max(len(t),1),
       sum(t.count(c) for c in "()")/n,
       (t.count("'")/n)]                        # contractions/apostrophes
    v+=[w.count(f)/n for f in FUNC]
    return np.array(v,float)

NOTE={}
for r in jl("notes.jsonl"): NOTE.setdefault((r["author"],r["condition"]),{})[r["fact_id"]]=r["text"]
for r in jl("local_notes.jsonl"): NOTE.setdefault((r["author"],"default"),{})[r["fact_id"]]=r["text"]
FACTS=[r["fact_id"] for r in jl("passages.jsonl")]

# build feature matrix over all (author,cond) notes, z-normalize columns
keys=list(NOTE.keys())
allrows=[]; idx={}
for k in keys:
    for f,t in NOTE[k].items():
        idx[(k,f)]=len(allrows); allrows.append(feats(t))
X=np.array(allrows); mu=X.mean(0); sd=X.std(0)+1e-9; X=(X-mu)/sd
def dist(k1,k2,f):
    a,b=idx.get((k1,f)),idx.get((k2,f))
    return float(np.linalg.norm(X[a]-X[b])) if a is not None and b is not None else None
def group_mean(pairs):
    ds=[dist(k1,k2,f) for (k1,k2) in pairs for f in FACTS if dist(k1,k2,f) is not None]
    return np.mean(ds), np.std(ds), len(ds)

D=("opus","default"); Sd=("sonnet","default"); Hd=("haiku","default")
L=("llama3.2:3b","default"); Q=("qwen3.5:4b","default"); G=("gemma4:e2b","default")
tones=["formal","casual","terse","franglais"]

print("=== mean stylometric distance for the SAME fact (z-space; higher = more divergent voices) ===")
for name,pairs in [
    ("within-Claude default (opus/sonnet/haiku)", [(D,Sd),(D,Hd),(Sd,Hd)]),
    ("within-local default (llama/qwen/gemma)",   [(L,Q),(L,G),(Q,G)]),
    ("one model across its OWN tones — opus",      [(("opus",a),("opus",b)) for i,a in enumerate(["default"]+tones) for b in (["default"]+tones)[i+1:]]),
    ("one model across its OWN tones — haiku",     [(("haiku",a),("haiku",b)) for i,a in enumerate(["default"]+tones) for b in (["default"]+tones)[i+1:]]),
    ("cross-family default (Claude vs local)",     [(D,L),(D,Q),(Sd,G),(Hd,L)]),
]:
    m,s,nn=group_mean(pairs); print(f"  {name:<44} {m:.3f}  (±{s:.3f}, n={nn})")
print("\nread: if within-Claude default is much SMALLER than within-local default and than a")
print("single model's own tone spread, the Claude natural voices are unusually clustered.")
