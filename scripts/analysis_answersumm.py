"""AnswerSumm (#1) dual-arm self-recall (M5) + content-selection divergence (M12).

Core trio gemma/llama3.2:3b/qwen3.5:4b (same as #0 local). For each arm:
  free  — each model summarized the source in its own voice (realistic; has content-selection)
  ctrl  — each model wrote up the SHARED key-points (content fixed, voice free)
same-content competition: own-note recall query must pick own note among the 3 (chance 1/3);
e5 vs BM25 residual, per model + pooled, fact-level bootstrap CI.

M12 (the confound guard, 0004 Part 6): entity/number overlap across the 3 authors' notes.
If free-arm overlap is much lower than ctrl, the free residual is inflated by content
selection, not voice — and ctrl is the trustworthy read. Compares to #0 local (+0.062).
CPU/e5, offline.
"""
import os, re, json, sys
sys.path.insert(0, os.path.dirname(__file__)); import englib
import numpy as np

AUTH=["gemma4:e2b","llama3.2:3b","qwen3.5:4b","haiku","sonnet"]; LAB=["gemma","llama","qwen","haiku","sonnet"]; DS="answersumm"
FACTS=englib.facts(DS)

def load_arm(arm):
    NOTE={}; RECALL={}
    for r in englib.load(DS,"local_notes.jsonl"):
        if r.get("condition")==arm: NOTE.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
    for r in englib.load(DS,"local_recall.jsonl"):
        if r.get("condition")==arm: RECALL.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
    return NOTE,RECALL

def compete(NOTE,RECALL):
    selfE={a:[] for a in AUTH}; selfB={a:[] for a in AUTH}
    for f in FACTS:
        notes=[NOTE.get(a,{}).get(f) for a in AUTH]
        if any(x is None for x in notes): continue
        demb=englib.enc_p(notes); bm=englib.BM25([englib.tok(t) for t in notes])
        for i,a in enumerate(AUTH):
            q=RECALL.get(a,{}).get(f)
            if q is None: continue
            qe=englib.enc_q(q)
            pe=int(np.argmax(demb@qe)); pb=int(np.argmax(bm.scores(englib.tok(q))))
            selfE[a].append(1 if pe==i else 0); selfB[a].append(1 if pb==i else 0)
    return selfE,selfB

def report_arm(arm):
    NOTE,RECALL=load_arm(arm); selfE,selfB=compete(NOTE,RECALL)
    have=[a for a in AUTH if selfE[a]]
    if not have: print(f"\n=== ARM={arm}: no data yet ==="); return None
    print(f"\n=== ARM={arm} — self-recall (chance {1/len(AUTH):.3f}, {len(AUTH)} authors, n_facts up to {len(FACTS)}) ===")
    allE=[]; allB=[]
    for a,l in zip(AUTH,LAB):
        if not selfE[a]: continue
        e=englib.boot(selfE[a]); b=englib.boot(selfB[a]); r=englib.resid(selfE[a],selfB[a]); allE+=selfE[a]; allB+=selfB[a]
        print(f"  {l:>6}: e5 {englib.fmt(e)}  bm25 {englib.fmt(b)}  resid {englib.fmt(r)}")
    print(f"  POOLED: e5 {englib.fmt(englib.boot(allE))}  bm25 {englib.fmt(englib.boot(allB))}  residual {englib.fmt(englib.resid(allE,allB))}")
    return {"arm":arm,"pooled_e5":englib.boot(allE),"pooled_bm25":englib.boot(allB),
            "pooled_resid":englib.resid(allE,allB),"n":len(allE)}

_num=re.compile(r"\d[\d,\.]*"); _cap=re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")
def content_toks(t): return set(_num.findall(t)) | set(w.lower() for w in _cap.findall(t))
def jac(a,b): return 1.0 if (not a and not b) else len(a&b)/max(1,len(a|b))
def divergence(arm):
    NOTE,_=load_arm(arm); ov=[]
    for f in FACTS:
        ns=[NOTE.get(a,{}).get(f) for a in AUTH]
        if any(x is None for x in ns): continue
        cs=[content_toks(t) for t in ns]
        ov.append(np.mean([jac(cs[i],cs[j]) for i in range(len(cs)) for j in range(i+1,len(cs))]))
    return float(np.mean(ov)) if ov else float('nan')

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    out={}
    for arm in ["free","ctrl"]:
        r=report_arm(arm)
        if r: out[arm]=r
    print("\n=== M12 content-selection overlap (entity/number Jaccard across the 3 authors) ===")
    df=divergence("free"); dc=divergence("ctrl")
    print(f"  free: {df:.3f}   ctrl: {dc:.3f}   (higher = more shared content; ctrl should exceed free if selection differs)")
    print("\n  reference — #0 msmarco local self-recall: pooled residual +0.062 [+0.002, +0.120]")
    out["divergence"]={"free":df,"ctrl":dc}
    json.dump(out, open(os.path.join(englib.results_root(DS),"analysis_answersumm.json"),"w"), indent=2, default=list)
    print(f"\nsaved -> results/{DS}/analysis_answersumm.json")
