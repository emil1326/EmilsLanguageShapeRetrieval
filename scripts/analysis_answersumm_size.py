"""AnswerSumm size ladder — self-recall by model size, both arms, RAW self-pick rates.

Per Emil: report the actual self-pick rates (e5 AND BM25 both), not a residual — if both
scorers show the bias, that's a real authorial signal. Same-content competition among the
qwen2.5 sizes present (each size's own-note recall query picks its own note; chance 1/k).
For each arm (free, ctrl): per-size e5 self-pick, BM25 self-pick, and the trend vs size.
CPU/e5, offline. Run after the ladder generation completes.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__)); import englib
import numpy as np

DS="answersumm"
LADDER=[("qwen2.5:0.5b",0.5),("qwen2.5:1.5b",1.5),("qwen2.5:3b",3.0),("qwen2.5:7b",7.0),("qwen2.5:14b",14.0)]
FACTS=englib.facts(DS)

def load_arm(arm):
    NOTE={}; RECALL={}
    for r in englib.load(DS,"local_notes.jsonl"):
        if r.get("condition")==arm: NOTE.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
    for r in englib.load(DS,"local_recall.jsonl"):
        if r.get("condition")==arm: RECALL.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
    return NOTE,RECALL

def run_arm(arm, authors):
    NOTE,RECALL=load_arm(arm)
    selfE={a:[] for a in authors}; selfB={a:[] for a in authors}
    for f in FACTS:
        notes=[NOTE.get(a,{}).get(f) for a in authors]
        if any(x is None for x in notes): continue
        demb=englib.enc_p(notes); bm=englib.BM25([englib.tok(t) for t in notes])
        for i,a in enumerate(authors):
            q=RECALL.get(a,{}).get(f)
            if q is None: continue
            qe=englib.enc_q(q)
            selfE[a].append(1 if int(np.argmax(demb@qe))==i else 0)
            selfB[a].append(1 if int(np.argmax(bm.scores(englib.tok(q))))==i else 0)
    return selfE,selfB

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    # only sizes that actually generated
    have=[(a,s) for a,s in LADDER if any(r.get("author")==a for r in englib.load(DS,"local_notes.jsonl"))]
    authors=[a for a,_ in have]; sizes=[s for _,s in have]
    if len(authors)<2: print("not enough sizes generated yet:", authors); raise SystemExit(0)
    chance=1/len(authors); out={}
    print(f"authors: {authors}  chance={chance:.3f}")
    for arm in ["free","ctrl"]:
        selfE,selfB=run_arm(arm,authors)
        print(f"\n=== ARM={arm} — self-pick by size (chance {chance:.3f}) ===")
        print(f"  {'size':>7} | {'e5 self':>20} | {'bm25 self':>20}")
        rows=[]
        for a,sz in zip(authors,sizes):
            if not selfE[a]: continue
            e=englib.boot(selfE[a]); b=englib.boot(selfB[a])
            rows.append((sz,e[0],b[0])); print(f"  {a.split(':')[1]:>7} | {englib.fmt(e):>20} | {englib.fmt(b):>20}")
        if len(rows)>=3:
            lp=np.log([r[0] for r in rows])
            for lab,c in [("e5",1),("bm25",2)]:
                y=np.array([r[c] for r in rows])
                if np.std(y)>0: print(f"  trend {lab} self-pick vs log(size): r={np.corrcoef(lp,y)[0,1]:+.2f}")
        out[arm]={"authors":authors,"sizes":sizes,"rows":rows}
    json.dump(out, open(os.path.join(englib.results_root(DS),"analysis_answersumm_size.json"),"w"), indent=2, default=list)
    print(f"\nsaved -> results/{DS}/analysis_answersumm_size.json")
