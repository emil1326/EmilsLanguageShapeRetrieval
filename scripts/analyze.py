"""The analysis engine — ONE dataset-agnostic driver that computes the whole metric set with
EVERY roster / K / z-basis pinned explicitly, and writes an append-only metrics ledger.

  python scripts/analyze.py <dataset> [metric ...]     # default: all CPU metrics

Why this exists (Emil, 2026-07-09): the scattered analysis_*.py scripts each re-loaded shared
note files and silently absorbed whatever authors had been appended — so a size-ladder note added
to local_notes.jsonl changed another competition's K (3->5) and stylometry's z-basis. Here every
computation names its ROSTER; the raw files stay append-only (never overwritten); results are
compared across datasets only at matched K. Math primitives (BM25, boot, e5 prefixes) come
byte-identical from englib (0004 Part 7 reproduction guard) — do not reimplement them here.

Ledger: results/<dataset>/metrics.jsonl, append-only, one row per number:
  {ts, git, dataset, metric, roster, arm, K, chance, scorer, subject, value, ci_lo, ci_hi, n, inputs}
The ledger is a DERIVED artifact — fully reproducible from the committed corpus. The never-overwrite
guarantee lives at the raw-data layer (notes/recall are only ever appended) + results/reconciliation.md.
"""
import os, sys, json, subprocess, datetime
sys.path.insert(0, os.path.dirname(__file__)); import englib
import numpy as np

# ---------------------------------------------------------------- canonical rosters (PINNED)
# core_local is the ONLY cross-dataset-comparable roster: same 3 vendors, natural voice, both datasets.
ROSTERS = {
    "msmarco": {
        "arms":       ["default"],                                   # paraphrase = single arm
        "core_local": ["llama3.2:3b", "qwen3.5:4b", "gemma4:e2b"],
        "claude":     ["opus", "sonnet", "haiku"],
        "all":        ["opus", "sonnet", "haiku", "llama3.2:3b", "qwen3.5:4b", "gemma4:e2b"],
        "ladder":     ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b", "qwen2.5:14b"],
        "tones":      ["formal", "casual", "terse", "franglais"],
        "excluded":   [],
    },
    "answersumm": {
        "arms":       ["free", "ctrl"],                              # dual-arm (0004 Part 6)
        "core_local": ["llama3.2:3b", "qwen3.5:4b", "gemma4:e2b"],
        "claude":     ["haiku", "sonnet", "opus"],                   # full tier (opus generated 2026-07-10)
        "all":        ["llama3.2:3b", "qwen3.5:4b", "gemma4:e2b", "haiku", "sonnet", "opus"],
        "ladder":     ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b", "qwen2.5:14b"],
        "tones":      ["formal", "casual", "terse", "franglais"],    # pending generation
        "excluded":   ["qwen3.5:9b"],                                # orphan — never in any competition
    },
}
LADDER_SIZE = {"qwen2.5:0.5b":0.5,"qwen2.5:1.5b":1.5,"qwen2.5:3b":3.0,"qwen2.5:7b":7.0,"qwen2.5:14b":14.0}
LAB = {"llama3.2:3b":"llama","qwen3.5:4b":"qwen","gemma4:e2b":"gemma","opus":"opus","sonnet":"sonnet","haiku":"haiku"}

def _git():
    try: return subprocess.check_output(["git","rev-parse","--short","HEAD"],cwd=englib.REPO).decode().strip()
    except Exception: return os.environ.get("GIT_SHA","unknown")
GIT=_git(); TS=datetime.datetime.now().isoformat(timespec="seconds")

# ---------------------------------------------------------------- dataset-aware note/recall loader
def _note_files(ds):
    # #0 keeps Claude (tones) in notes.jsonl + claude_recall.jsonl, local in local_*; #1 keeps everything in local_*.
    if ds in englib.BASELINE: return [("notes.jsonl","claude_recall.jsonl"), ("local_notes.jsonl","local_recall.jsonl")]
    return [("local_notes.jsonl","local_recall.jsonl")]

def load_nr(ds, arm, authors):
    """NOTE[author][fact], RECALL[author][fact] for the given arm(=condition), restricted to `authors`."""
    aset=set(authors); NOTE={}; RECALL={}
    for nf,rf in _note_files(ds):
        for r in englib.load(ds,nf):
            if r.get("condition")==arm and r["author"] in aset: NOTE.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
        for r in englib.load(ds,rf):
            if r.get("condition")==arm and r["author"] in aset: RECALL.setdefault(r["author"],{})[r["fact_id"]]=r["text"]
    return NOTE,RECALL

# ---------------------------------------------------------------- ledger
_LEDGER=[]
def emit(ds, metric, roster, arm, K, chance, scorer, subject, tup, n, inputs, **extra):
    """tup = (mean, ci_lo, ci_hi) from englib.boot/resid; append one ledger row."""
    row={"ts":TS,"git":GIT,"dataset":ds,"metric":metric,"roster":roster,"arm":arm,"K":K,"chance":chance,
         "scorer":scorer,"subject":subject,"value":round(tup[0],4),"ci_lo":round(tup[1],4),"ci_hi":round(tup[2],4),
         "n":n,"inputs":inputs}
    row.update(extra); _LEDGER.append(row); return row

_KEY=("dataset","metric","roster","arm","scorer","subject")
def flush_ledger(ds):
    """Upsert: rows computed THIS run replace their same-key rows; every other prior row is kept.
    So a partial re-run (one metric) never nukes the rest of the ledger (never-overwrite)."""
    path=os.path.join(englib.results_root(ds),"metrics.jsonl")
    fresh_keys={tuple(r[k] for k in _KEY) for r in _LEDGER}
    kept=[r for r in englib.jl(path) if tuple(r.get(k) for k in _KEY) not in fresh_keys]
    with open(path,"w",encoding="utf-8") as f:
        for r in kept+_LEDGER: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(f"\nledger -> {os.path.relpath(path,englib.REPO)}  ({len(_LEDGER)} updated, {len(kept)} kept, {len(kept)+len(_LEDGER)} total)")

# ---------------------------------------------------------------- M5 self-recall (same-content competition)
def self_recall(ds, roster_name, arm):
    authors=ROSTERS[ds][roster_name]; K=len(authors); chance=1.0/K
    NOTE,RECALL=load_nr(ds,arm,authors); FACTS=englib.facts(ds)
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
    have=[a for a in authors if selfE[a]]
    if not have: print(f"  [self_recall {roster_name}/{arm}] no data"); return
    inputs=[nf for nf,_ in _note_files(ds)]
    allE=[]; allB=[]
    print(f"\n=== self_recall · {ds} · roster={roster_name} (K={K}, chance {chance:.3f}) · arm={arm} ===")
    for a in authors:
        if not selfE[a]: continue
        e=englib.boot(selfE[a]); b=englib.boot(selfB[a]); r=englib.resid(selfE[a],selfB[a]); allE+=selfE[a]; allB+=selfB[a]
        lab=LAB.get(a,a)
        print(f"  {lab:>7}: e5 {englib.fmt(e)}  bm25 {englib.fmt(b)}  resid {englib.fmt(r)}")
        emit(ds,"self_recall",roster_name,arm,K,chance,"e5",lab,e,len(selfE[a]),inputs)
        emit(ds,"self_recall",roster_name,arm,K,chance,"bm25",lab,b,len(selfB[a]),inputs)
        emit(ds,"self_recall",roster_name,arm,K,chance,"residual",lab,r,len(selfE[a]),inputs)
    pe=englib.boot(allE); pb=englib.boot(allB); pr=englib.resid(allE,allB)
    print(f"  POOLED : e5 {englib.fmt(pe)}  bm25 {englib.fmt(pb)}  resid {englib.fmt(pr)}")
    emit(ds,"self_recall",roster_name,arm,K,chance,"e5","pooled",pe,len(allE),inputs)
    emit(ds,"self_recall",roster_name,arm,K,chance,"bm25","pooled",pb,len(allB),inputs)
    emit(ds,"self_recall",roster_name,arm,K,chance,"residual","pooled",pr,len(allE),inputs)

# ---------------------------------------------------------------- M5g fidelity-gated self-recall
def self_recall_gated(ds, roster_name="core_local", arm=None):
    """Same-content self-recall with the fidelity premise ENFORCED: drop any fact where a competitor's
    note is Fable-flagged unfaithful (a drifted note is different content -> trivially self-identifiable,
    which inflates raw self-pick). Requires results/<ds>/fidelity.jsonl; absent (e.g. #0 paraphrase,
    drift≈0) it is a no-op and skipped. This is the parity-correct headline vs #0."""
    arm=arm or ("default" if ds in englib.BASELINE else "free")
    frows=englib.jl(os.path.join(englib.results_root(ds),"fidelity.jsonl"))
    if not frows or "faithful" not in frows[0] or "author" not in frows[0]:
        print(f"\n=== self_recall_gated · {ds}/{arm}: no per-fact fidelity gate (paraphrase drift≈0 — no-op, skip) ==="); return
    faith={(r["fact_id"],r["author"]):r["faithful"] for r in frows}
    authors=ROSTERS[ds][roster_name]; K=len(authors); chance=1.0/K
    NOTE,RECALL=load_nr(ds,arm,authors); FACTS=englib.facts(ds)
    selfE={a:[] for a in authors}; selfB={a:[] for a in authors}; used=0; dropped=0
    for f in FACTS:
        notes=[NOTE.get(a,{}).get(f) for a in authors]
        if any(x is None for x in notes): continue
        if not all(faith.get((f,a),True) for a in authors): dropped+=1; continue
        used+=1; demb=englib.enc_p(notes); bm=englib.BM25([englib.tok(t) for t in notes])
        for i,a in enumerate(authors):
            q=RECALL.get(a,{}).get(f)
            if q is None: continue
            qe=englib.enc_q(q); selfE[a].append(1 if int(np.argmax(demb@qe))==i else 0); selfB[a].append(1 if int(np.argmax(bm.scores(englib.tok(q))))==i else 0)
    allE=[x for a in authors for x in selfE[a]]; allB=[x for a in authors for x in selfB[a]]
    if not allE: print(f"  [self_recall_gated {roster_name}/{arm}] no data"); return
    e=englib.boot(allE); b=englib.boot(allB); r=englib.resid(allE,allB)
    print(f"\n=== self_recall_gated · {ds} · {roster_name}/{arm} (K={K}, chance {chance:.3f}) — {used} faithful facts, {dropped} dropped for drift ===")
    print(f"  POOLED: e5 {englib.fmt(e)}  bm25 {englib.fmt(b)}  resid {englib.fmt(r)}   (vs ungated & vs #0 baseline)")
    inputs=[nf for nf,_ in _note_files(ds)]+["fidelity.jsonl"]
    for sc,tp in [("e5",e),("bm25",b),("residual",r)]:
        emit(ds,"self_recall_gated",roster_name,arm,K,chance,sc,"pooled",tp,len(allE),inputs,facts_clean=used,facts_dropped=dropped)

# ---------------------------------------------------------------- M8 size ladder
def size_ladder(ds, arm):
    authors=[a for a in ROSTERS[ds]["ladder"] if any(r.get("author")==a for r in englib.load(ds,_note_files(ds)[-1][0]))]
    if len(authors)<3: print(f"  [size_ladder/{arm}] <3 sizes present"); return
    K=len(authors); chance=1.0/K; NOTE,RECALL=load_nr(ds,arm,authors); FACTS=englib.facts(ds)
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
    inputs=[_note_files(ds)[-1][0]]; sizes=[LADDER_SIZE[a] for a in authors]
    print(f"\n=== size_ladder · {ds} (K={K}, chance {chance:.3f}) · arm={arm} · INVALID:0.5b regurgitates<2B floor ===")
    es=[]; bs=[]
    for a,sz in zip(authors,sizes):
        if not selfE[a]: continue
        e=englib.boot(selfE[a]); b=englib.boot(selfB[a]); es.append(e[0]); bs.append(b[0])
        print(f"  {a.split(':')[1]:>6} ({sz:>4}B): e5 {englib.fmt(e)}  bm25 {englib.fmt(b)}")
        emit(ds,"size_ladder","ladder",arm,K,chance,"e5",a,e,len(selfE[a]),inputs,params_b=sz)
        emit(ds,"size_ladder","ladder",arm,K,chance,"bm25",a,b,len(selfB[a]),inputs,params_b=sz)
    if len(es)>=3:
        lp=np.log(sizes[:len(es)])
        re5=float(np.corrcoef(lp,es)[0,1]); rbm=float(np.corrcoef(lp,bs)[0,1])
        print(f"  trend vs log(size): e5 r={re5:+.2f}  bm25 r={rbm:+.2f}")
        emit(ds,"size_ladder_trend","ladder",arm,K,chance,"e5","pearson_r_logsize",(re5,re5,re5),len(es),inputs)
        emit(ds,"size_ladder_trend","ladder",arm,K,chance,"bm25","pearson_r_logsize",(rbm,rbm,rbm),len(es),inputs)

# ---------------------------------------------------------------- M2 compression / corpus stats
def _source_text(ds):
    """{fact_id: ACTUAL source} — the long thread (sources.jsonl source_text) for #1; the passage for #0."""
    rows=englib.load(ds,"sources.jsonl")
    if rows and "source_text" in rows[0]: return {r["fact_id"]:r["source_text"] for r in rows}
    return {r["fact_id"]:r.get("passage","") for r in englib.load(ds,"passages.jsonl")}
def _human_note(ds):
    """{fact_id: human reference note} — sources.jsonl human_note (#1); the passage doubles as it (#0)."""
    rows=englib.load(ds,"sources.jsonl")
    if rows and "human_note" in rows[0]: return {r["fact_id"]:r["human_note"] for r in rows}
    return {r["fact_id"]:r.get("passage","") for r in englib.load(ds,"passages.jsonl")}
def _human_query(ds):
    rows=englib.load(ds,"sources.jsonl")
    if rows and "query" in rows[0]: return {r["fact_id"]:r["query"] for r in rows}
    return {r["fact_id"]:r.get("query","") for r in englib.load(ds,"passages.jsonl")}
def _wc(t): return len(englib.tok(t or ""))
def _stat(vals): return (float(np.median(vals)),float(np.percentile(vals,25)),float(np.percentile(vals,75)))

def compression(ds):
    SRC=_source_text(ds); HN=_human_note(ds)
    src_w=[_wc(t) for t in SRC.values() if t]
    print(f"\n=== compression · {ds} (source = the real document; ratio = source_words / note_words) ===")
    print(f"  n_facts={len(SRC)}  source median_words={int(np.median(src_w))}")
    inputs=["sources.jsonl"] if englib.load(ds,"sources.jsonl") else ["passages.jsonl"]
    emit(ds,"compression","source","-",0,0,"words","source_median",_stat(src_w),len(src_w),inputs)
    hn_w=[_wc(HN[f]) for f in SRC if HN.get(f)]
    if hn_w:
        hr=[_wc(SRC[f])/max(1,_wc(HN[f])) for f in SRC if HN.get(f) and SRC.get(f)]
        print(f"  human   : note_med={int(np.median(hn_w))}w  compression={np.median(hr):.1f}x")
        emit(ds,"compression","human","-",0,0,"note_words","human",_stat(hn_w),len(hn_w),inputs)
        emit(ds,"compression","human","-",0,0,"ratio","human",_stat(hr),len(hr),inputs)
    for arm in ROSTERS[ds]["arms"]:
        for a in ROSTERS[ds]["core_local"]+ROSTERS[ds]["claude"]:
            NOTE,_=load_nr(ds,arm,[a]); fids=[f for f in SRC if NOTE.get(a,{}).get(f)]
            if not fids: continue
            nw=[_wc(NOTE[a][f]) for f in fids]; ratios=[_wc(SRC[f])/max(1,_wc(NOTE[a][f])) for f in fids if SRC.get(f)]
            print(f"  {arm:>5} {LAB.get(a,a):>7}: note_med={int(np.median(nw))}w  compression={np.median(ratios):.1f}x")
            emit(ds,"compression","core",arm,0,0,"note_words",LAB.get(a,a),_stat(nw),len(nw),inputs)
            emit(ds,"compression","core",arm,0,0,"ratio",LAB.get(a,a),_stat(ratios),len(ratios),inputs)

# ---------------------------------------------------------------- M11 stylometry (PINNED z-basis)
import re as _re
_wre=_re.compile(r"[A-Za-zÀ-ÿ']+")
_FUNC=("the a an and or but of to in on at for with as is are was were be been am i you he she it we they "
       "this that these those my your his her our their not no so if then than out up down about over "
       "just very really actually well like yeah pis genre tsu ben").split()
def _feats(t):
    w=_wre.findall(t.lower()); n=len(w) or 1
    sents=[s for s in _re.split(r"[.!?]+",t) if s.strip()] or [t]
    caps=sum(1 for c in t if c.isupper()); dig=sum(1 for c in t if c.isdigit())
    v=[len(w)/len(sents),len(set(w))/n,sum(t.count(c) for c in ",;:")/n,(t.count("-")+t.count("—"))/n,
       t.count("$")/n,dig/max(len(t),1),caps/max(len(t),1),sum(t.count(c) for c in "()")/n,(t.count("'")/n)]
    v+=[w.count(f)/n for f in _FUNC]; return np.array(v,float)

def stylometry(ds):
    """z-basis PINNED to the canonical roster (core_local default/free + claude default/free +
    claude tones) — the size ladder + orphan are NEVER in the basis, so the numbers are stable."""
    arm0="default" if ds in englib.BASELINE else "free"   # the natural-voice arm for this dataset
    NOTE={}
    # claude natural voice (arm0) + tones; core local natural voice — ALL keyed by (author, cond)
    for a in ROSTERS[ds]["claude"]:
        for cond in [arm0]+ROSTERS[ds]["tones"]:
            N,_=load_nr(ds,cond,[a])
            for fid,t in N.get(a,{}).items(): NOTE.setdefault((a,cond),{})[fid]=t
    for a in ROSTERS[ds]["core_local"]:
        N,_=load_nr(ds,arm0,[a])
        for fid,t in N.get(a,{}).items(): NOTE.setdefault((a,arm0),{})[fid]=t
    FACTS=englib.facts(ds)
    allrows=[]; idx={}
    for k in NOTE:
        for f,t in NOTE[k].items(): idx[(k,f)]=len(allrows); allrows.append(_feats(t))
    if not allrows: print(f"  [stylometry] no notes"); return
    X=np.array(allrows); mu=X.mean(0); sd=X.std(0)+1e-9; X=(X-mu)/sd
    def dist(k1,k2,f):
        a,b=idx.get((k1,f)),idx.get((k2,f)); return float(np.linalg.norm(X[a]-X[b])) if a is not None and b is not None else None
    def gm(pairs):
        ds_=[dist(k1,k2,f) for (k1,k2) in pairs for f in FACTS if dist(k1,k2,f) is not None]
        return (float(np.mean(ds_)),float(np.std(ds_)),len(ds_)) if ds_ else (float('nan'),0,0)
    cl=ROSTERS[ds]["claude"]; lo=ROSTERS[ds]["core_local"]
    def pairs(group,cond): return [((group[i],cond),(group[j],cond)) for i in range(len(group)) for j in range(i+1,len(group))]
    print(f"\n=== stylometry · {ds} (z-basis PINNED: claude+tones+core_local, ladder excluded) ===")
    inputs=[nf for nf,_ in _note_files(ds)]
    for name,ps in [("within_claude_default",pairs(cl,arm0)),("within_local_default",pairs(lo,arm0)),
                    ("cross_family_default",[((cl[0],arm0),(lo[0],arm0)),((cl[-1],arm0),(lo[-1],arm0))])]:
        m,s,nn=gm(ps)
        if nn: print(f"  {name:<26} {m:.3f} (±{s:.3f}, n={nn})"); emit(ds,"stylometry",name,arm0,0,0,"z_distance","mean",(m,m-1.96*s/max(1,nn)**.5,m+1.96*s/max(1,nn)**.5),nn,inputs,sd=round(s,3))

# ---------------------------------------------------------------- M12 content divergence (dual-arm only)
_num=_re.compile(r"\d[\d,\.]*"); _cap=_re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")
def _ctoks(t): return set(_num.findall(t)) | set(w.lower() for w in _cap.findall(t))
def _jac(a,b): return 1.0 if (not a and not b) else len(a&b)/max(1,len(a|b))
def divergence(ds):
    if len(ROSTERS[ds]["arms"])<2: print(f"\n=== divergence · {ds}: single-arm (paraphrase) — content fixed by construction ==="); return
    authors=ROSTERS[ds]["core_local"]; FACTS=englib.facts(ds); inputs=["local_notes.jsonl"]
    print(f"\n=== content_divergence · {ds} (entity/number Jaccard across core_local, roster pinned) ===")
    for arm in ROSTERS[ds]["arms"]:
        NOTE,_=load_nr(ds,arm,authors); ov=[]
        for f in FACTS:
            ns=[NOTE.get(a,{}).get(f) for a in authors]
            if any(x is None for x in ns): continue
            cs=[_ctoks(t) for t in ns]; ov.append(np.mean([_jac(cs[i],cs[j]) for i in range(len(cs)) for j in range(i+1,len(cs))]))
        if ov:
            m=float(np.mean(ov)); print(f"  {arm}: overlap={m:.3f}")
            emit(ds,"content_divergence","core_local",arm,len(authors),0,"jaccard","mean",(m,float(np.percentile(ov,2.5)),float(np.percentile(ov,97.5))),len(ov),inputs)

# ---------------------------------------------------------------- M3 authorship (human vs AI, same content, human query)
def authorship(ds):
    """Same-content competition [human_note + core_local]; the HUMAN query must pick a note.
    P(human note picked) vs chance 1/K tells whether the human query prefers human-authored notes.
    residual e5-bm25 separates a genuine shape preference from lexical/word-overlap."""
    arm0="default" if ds in englib.BASELINE else "free"
    HN=_human_note(ds); HQ=_human_query(ds); ai=ROSTERS[ds]["core_local"]
    NOTE,_=load_nr(ds,arm0,ai); authors=["human"]+ai; K=len(authors); chance=1.0/K; FACTS=englib.facts(ds)
    hE=[]; hB=[]
    for f in FACTS:
        notes=[HN.get(f)]+[NOTE.get(a,{}).get(f) for a in ai]; hq=HQ.get(f)
        if not hq or any(x is None for x in notes): continue
        demb=englib.enc_p(notes); bm=englib.BM25([englib.tok(t) for t in notes]); qe=englib.enc_q(hq)
        hE.append(1 if int(np.argmax(demb@qe))==0 else 0); hB.append(1 if int(np.argmax(bm.scores(englib.tok(hq))))==0 else 0)
    if not hE: print(f"\n=== authorship · {ds}: no human query/note ==="); return
    e=englib.boot(hE); b=englib.boot(hB); r=englib.resid(hE,hB); inputs=["sources.jsonl" if englib.load(ds,"sources.jsonl") else "passages.jsonl","local_notes.jsonl"]
    print(f"\n=== authorship · {ds} (human query picks human note among [human+core_local], K={K}, chance {chance:.3f}) ===")
    print(f"  human_pick: e5 {englib.fmt(e)}  bm25 {englib.fmt(b)}  resid {englib.fmt(r)}   (>{chance:.2f} = human query prefers the human note)")
    emit(ds,"authorship","human_vs_core",arm0,K,chance,"e5","human_pick",e,len(hE),inputs)
    emit(ds,"authorship","human_vs_core",arm0,K,chance,"bm25","human_pick",b,len(hB),inputs)
    emit(ds,"authorship","human_vs_core",arm0,K,chance,"residual","human_pick",r,len(hE),inputs)

# ---------------------------------------------------------------- M6 tone alignment (manufactured shape)
def _tone_note(ds, author, tone):
    f="notes.jsonl" if ds in englib.BASELINE else "local_notes.jsonl"
    return {r["fact_id"]:r["text"] for r in englib.load(ds,f) if r["author"]==author and r.get("condition")==tone}
def _tone_query(ds, author, tone):
    # #0: passage-derived tone query (queries.jsonl). #1: tone-recall query (local_recall.jsonl). Recorded as query_type.
    f="queries.jsonl" if ds in englib.BASELINE else "local_recall.jsonl"
    return {r["fact_id"]:r["text"] for r in englib.load(ds,f) if r["author"]==author and r.get("condition")==tone}

def tone_alignment(ds):
    """Per Claude author the 4 tone-notes compete; a tone-X query picks the tone-X note (chance 1/4).
    Manufactured-shape test: strong self-pick that is lexical (bm25>=e5) means e5 discounts the match."""
    authors=ROSTERS[ds]["claude"]; tones=ROSTERS[ds]["tones"]; FACTS=englib.facts(ds)
    qtype="passage" if ds in englib.BASELINE else "recall"; allE=[]; allB=[]
    for A in authors:
        NN={t:_tone_note(ds,A,t) for t in tones}; QQ={t:_tone_query(ds,A,t) for t in tones}
        if any(not NN[t] for t in tones): continue
        for f in FACTS:
            notes=[NN[t].get(f) for t in tones]
            if any(x is None for x in notes): continue
            demb=englib.enc_p(notes); bm=englib.BM25([englib.tok(x) for x in notes])
            for i,t in enumerate(tones):
                q=QQ[t].get(f)
                if q is None: continue
                qe=englib.enc_q(q)
                allE.append(1 if int(np.argmax(demb@qe))==i else 0); allB.append(1 if int(np.argmax(bm.scores(englib.tok(q))))==i else 0)
    if not allE: print(f"\n=== tone_alignment · {ds}: tones not generated yet ==="); return
    e=englib.boot(allE); b=englib.boot(allB); r=englib.resid(allE,allB); chance=1.0/len(tones)
    print(f"\n=== tone_alignment · {ds} (tone-X {qtype}-query picks tone-X note /{len(tones)}, chance {chance:.3f}) ===")
    print(f"  e5 {englib.fmt(e)}  bm25 {englib.fmt(b)}  resid {englib.fmt(r)}  (bm25>=e5 ⇒ tone-match is lexical)")
    inputs=["notes.jsonl","queries.jsonl"] if ds in englib.BASELINE else ["local_notes.jsonl","local_recall.jsonl"]
    for sc,tp in [("e5",e),("bm25",b),("residual",r)]:
        emit(ds,"tone_alignment","claude_tones","-",len(tones),chance,sc,"pooled",tp,len(allE),inputs,query_type=qtype)

# ---------------------------------------------------------------- M1 fidelity (Fable-5 blinded judge)
def fidelity(ds):
    # #0's verdicts live in fidelity_public.jsonl with a `keep` flag; results/fidelity.jsonl is the older
    # skeleton corpus and has no `faithful` field, so reading it here used to crash the #0 run.
    fname="fidelity_public.jsonl" if ds in englib.BASELINE else "fidelity.jsonl"
    path=os.path.join(englib.results_root(ds),fname); rows=englib.jl(path)
    for r in rows: r.setdefault("faithful",r.get("keep"))
    if not rows: print(f"\n=== fidelity · {ds}: no fidelity.jsonl yet (run the Fable judge) ==="); return
    from collections import defaultdict
    agg=defaultdict(lambda:[0,0])
    for r in rows: agg[r["author"]][0]+=int(r["faithful"]); agg[r["author"]][1]+=1
    arm="default" if ds in englib.BASELINE else "free"
    print(f"\n=== fidelity · {ds} (Fable-5 blinded, {arm} arm) ===")
    ok_all=0; n_all=0
    for a in ROSTERS[ds]["core_local"]+ROSTERS[ds]["claude"]:
        if a not in agg: continue
        ok,n=agg[a]; ok_all+=ok; n_all+=n; rate=ok/max(1,n)
        print(f"  {LAB.get(a,a):>7}: {ok}/{n} faithful ({rate:.3f})")
        emit(ds,"fidelity","core",arm,0,0,"faithful_rate",LAB.get(a,a),(rate,rate,rate),n,[fname])
    if n_all:
        pr=ok_all/n_all; print(f"  POOLED : {ok_all}/{n_all} ({pr:.3f})")
        emit(ds,"fidelity","core",arm,0,0,"faithful_rate","pooled",(pr,pr,pr),n_all,[fname])

# ---------------------------------------------------------------- driver
ALL={"compression":compression,"stylometry":stylometry,"divergence":divergence,"authorship":authorship,
     "tone_alignment":tone_alignment,"fidelity":fidelity,"self_recall_gated":self_recall_gated}
if __name__=="__main__":
    if len(sys.argv)<2: sys.exit("usage: analyze.py <dataset> [metric ...]")
    ds=sys.argv[1]; os.environ["DATASET"]=ds
    if ds not in ROSTERS: sys.exit(f"unknown dataset {ds}; known: {list(ROSTERS)}")
    sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    which=sys.argv[2:] or ["self_recall","self_recall_gated","size_ladder","compression","stylometry","divergence","authorship","tone_alignment","fidelity"]
    print(f"### analyze {ds} @ git {GIT} — metrics: {which}")
    for m in which:
        if m=="self_recall":
            for arm in ROSTERS[ds]["arms"]:
                for roster in ["core_local","claude","all"]:
                    if len(ROSTERS[ds][roster])>=2: self_recall(ds,roster,arm)
        elif m=="size_ladder":
            for arm in ROSTERS[ds]["arms"]: size_ladder(ds,arm)
        elif m in ALL: ALL[m](ds)
        else: print(f"  [skip unknown metric {m}]")
    flush_ledger(ds)
