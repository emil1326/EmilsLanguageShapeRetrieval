"""Cross-dataset relation layer — the section that puts the datasets IN RELATION (Emil, 2026-07-09).

Reads each dataset's append-only ledger (results/<ds>/metrics.jsonl) and reports the comparisons
that only make sense ACROSS datasets. Designed for N datasets; today #0 (paraphrase) vs #1 (summ).

THE COMPARABLE UNIT (stated up front, non-negotiable): self-pick is compared only at MATCHED K,
on the SAME roster, on the natural-voice arm:
    #0  core_local · arm=default   <->   #1  core_local · arm=free
Both are "3 same-vendor local models, own voice, own-note recall, chance 1/3". #1-ctrl has no #0
twin (paraphrase has no shared-keypoints arm), so it is reported #1-internal only, never mapped to #0.

Also computes the per-fact cross-metric relations that were never run on either dataset:
compression->self-pick, divergence->residual, e5-self vs bm25-self agreement.

  python scripts/cross_dataset.py         # writes results/cross_dataset.md + .json
CPU/e5, offline.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__)); import englib, analyze
import numpy as np  # spearman is hand-rolled below (no scipy dependency)

def ledger(ds):
    path=os.path.join(englib.results_root(ds),"metrics.jsonl")
    L={}
    for r in englib.jl(path): L[(r["metric"],r["roster"],r["arm"],r["scorer"],r["subject"])]=r
    return L

def g(L,metric,roster,arm,scorer,subject="pooled"):
    r=L.get((metric,roster,arm,scorer,subject)); return r["value"] if r else float("nan")
def gci(L,metric,roster,arm,scorer,subject="pooled"):
    r=L.get((metric,roster,arm,scorer,subject)); return (r["value"],r["ci_lo"],r["ci_hi"]) if r else (float("nan"),)*3

def spearman(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    # average ranks over ties: self-pick per fact only takes the values 0, 1/3, 2/3, 1, so an
    # argsort(argsort()) rank orders the ties arbitrarily and makes rho depend on row order
    def rank(v):
        _,inv,cnt=np.unique(v,return_inverse=True,return_counts=True); end=np.cumsum(cnt)
        return (end-(cnt-1)/2.0)[inv]
    rx=rank(x); ry=rank(y)
    if np.std(rx)==0 or np.std(ry)==0: return float("nan")
    return float(np.corrcoef(rx,ry)[0,1])

# ---- per-fact self-pick vectors (for the cross-metric relations) ----
def perfact_selfpick(ds, roster_name, arm):
    authors=analyze.ROSTERS[ds][roster_name]; NOTE,RECALL=analyze.load_nr(ds,arm,authors); FACTS=englib.facts(ds)
    rows=[]  # per fact: (fact_id, mean_e5_selfpick, mean_bm25_selfpick, n_authors)
    for f in FACTS:
        notes=[NOTE.get(a,{}).get(f) for a in authors]
        if any(x is None for x in notes): continue
        demb=englib.enc_p(notes); bm=englib.BM25([englib.tok(t) for t in notes]); e=[]; b=[]
        for i,a in enumerate(authors):
            q=RECALL.get(a,{}).get(f)
            if q is None: continue
            qe=englib.enc_q(q)
            e.append(1 if int(np.argmax(demb@qe))==i else 0); b.append(1 if int(np.argmax(bm.scores(englib.tok(q))))==i else 0)
        if e: rows.append((f,float(np.mean(e)),float(np.mean(b)),len(e)))
    return rows

def perfact_compression(ds, arm):
    SRC=analyze._source_text(ds); authors=analyze.ROSTERS[ds]["core_local"]; out={}
    for a in authors:
        NOTE,_=analyze.load_nr(ds,arm,[a])
        for f,t in NOTE.get(a,{}).items():
            if SRC.get(f): out.setdefault(f,[]).append(analyze._wc(SRC[f])/max(1,analyze._wc(t)))
    return {f:float(np.mean(v)) for f,v in out.items()}

def main():
    L0=ledger("msmarco"); L1=ledger("answersumm")
    out={"comparable_unit":"#0 core_local/default  <->  #1 core_local/free  (K=3, chance 1/3, own voice)"}
    md=["# Cross-dataset relations — #0 paraphrase vs #1 summarization\n",
        "**Comparable unit:** `#0 core_local·default` ↔ `#1 core_local·free` — 3 same-vendor local models, own",
        "voice, own-note recall, chance 1/3. #1-ctrl is #1-internal only (paraphrase has no ctrl twin).\n"]

    # 1) THE relation: self-pick vs compression, matched K
    c0=g(L0,"compression","source","-","words","source_median"); c1=g(L1,"compression","source","-","words","source_median")
    e0=gci(L0,"self_recall","core_local","default","e5"); b0=gci(L0,"self_recall","core_local","default","bm25"); r0=gci(L0,"self_recall","core_local","default","residual")
    e1=gci(L1,"self_recall","core_local","free","e5");    b1=gci(L1,"self_recall","core_local","free","bm25");    r1=gci(L1,"self_recall","core_local","free","residual")
    ge1=gci(L1,"self_recall_gated","core_local","free","e5"); gb1=gci(L1,"self_recall_gated","core_local","free","bm25")
    grow=L1.get(("self_recall_gated","core_local","free","e5","pooled")); gclean=grow.get("facts_clean") if grow else "?"
    md+=["## 1. Self-pick rises sharply with compression — but the rise is lexical (matched K=3)\n",
         "| quantity | #0 paraphrase | #1 summarization | Δ |",
         "|---|---|---|---|",
         f"| source length (median words) | {c0:.0f} | {c1:.0f} | ×{c1/c0:.1f} |",
         f"| e5 self-pick | {e0[0]:.3f} [{e0[1]:.3f},{e0[2]:.3f}] | {e1[0]:.3f} [{e1[1]:.3f},{e1[2]:.3f}] | **{e1[0]-e0[0]:+.3f}** |",
         f"| bm25 self-pick | {b0[0]:.3f} [{b0[1]:.3f},{b0[2]:.3f}] | {b1[0]:.3f} [{b1[1]:.3f},{b1[2]:.3f}] | **{b1[0]-b0[0]:+.3f}** |",
         f"| **e5 self-pick — FIDELITY-GATED** | {e0[0]:.3f} (drift≈0) | **{ge1[0]:.3f}** [{ge1[1]:.3f},{ge1[2]:.3f}] (n={gclean} faithful) | **{ge1[0]-e0[0]:+.3f}** |",
         f"| **bm25 self-pick — FIDELITY-GATED** | {b0[0]:.3f} | **{gb1[0]:.3f}** [{gb1[1]:.3f},{gb1[2]:.3f}] | **{gb1[0]-b0[0]:+.3f}** |",
         f"| residual (e5−bm25) | {r0[0]:+.3f} [{r0[1]:+.3f},{r0[2]:+.3f}] | {r1[0]:+.3f} [{r1[1]:+.3f},{r1[2]:+.3f}] | {r1[0]-r0[0]:+.3f} |\n",
         "**The comparability fix (fidelity gate).** #1's local models drift on ~1/4 of summaries; a drifted note is",
         "*different* content, so it is trivially self-identifiable — inflating raw self-pick exactly where drift",
         f"happens. #0 is effectively drift-free (paraphrase). So the parity-correct comparison drops any fact where a",
         f"competitor drifted (n={gclean}/150 survive): e5 **{e0[0]:.3f} → {ge1[0]:.3f}** (ungated was {e1[0]:.3f} — modestly",
         "inflated). The jump **survives** the gate.\n",
         f"**Read:** {c1/c0:.0f}× more compression lifts self-pick sharply and **both scorers rise together** (gated e5",
         f"{ge1[0]:.3f}, bm25 {gb1[0]:.3f}), so the fingerprint compression unlocks is **lexical** (word choice / what's",
         f"kept); the paraphrase-invariant residual stays small in both ({r0[0]:+.3f} → {r1[0]:+.3f}). Caveat: the recall",
         "query is written *from* the note it must find, so part of the self-pick is note→query derivation, not voice.\n"]
    out["self_pick_vs_compression"]={"compression_x":c1/c0,"e5":[e0,e1],"bm25":[b0,b1],"residual":[r0,r1],"gated_e5":ge1,"gated_bm25":gb1,"gated_n":gclean}

    # 2) stylometry flip
    sc0=g(L0,"stylometry","within_claude_default","default","z_distance","mean"); sl0=g(L0,"stylometry","within_local_default","default","z_distance","mean")
    sc1=g(L1,"stylometry","within_claude_default","free","z_distance","mean");     sl1=g(L1,"stylometry","within_local_default","free","z_distance","mean")
    md+=["## 2. Claude-voice homogeneity holds in both datasets — but attenuates under summarization\n",
         "| within-group style distance (z-basis incl. tones, both) | #0 paraphrase | #1 summarization |",
         "|---|---|---|",
         f"| within-Claude | {sc0:.2f} | {sc1:.2f} |",
         f"| within-local | {sl0:.2f} | {sl1:.2f} |",
         f"| Claude − local | **{sc0-sl0:+.2f}** (Claude tighter) | **{sc1-sl1:+.2f}** (Claude still tighter) |\n",
         "**Read:** the §8.2 caveat — Claude's natural voices cluster more tightly than the locals' — **holds in",
         f"both tasks** ({sc0-sl0:+.2f} → {sc1-sl1:+.2f}), but the gap **shrinks by ~{(1-(sl1-sc1)/(sl0-sc0))*100:.0f}%** under real",
         "compression: given room to impose a summary voice, Claude's tiers diverge more than they do on a",
         "1-sentence paraphrase. So the homogeneity is real but partly task-induced, weakening (not proving) the",
         "harness-artifact reading of the within-Claude null. (Full opus/sonnet/haiku tier on both — a fair 3-pair comparison.)\n"]
    out["stylometry_flip"]={"within_claude":[sc0,sc1],"within_local":[sl0,sl1]}

    # 3) size ladder contrast — with AND without the invalid 0.5B rung
    def trend_excl_small(L, arm, scorer):
        rows=[(r["params_b"],r["value"]) for k,r in L.items() if k[0]=="size_ladder" and k[2]==arm and k[3]==scorer and r.get("params_b",0)>=1.0]
        if len(rows)<3: return float("nan")
        rows.sort(); lp=np.log([p for p,_ in rows]); y=np.array([v for _,v in rows])
        return float(np.corrcoef(lp,y)[0,1]) if np.std(y)>0 else float("nan")
    t0=g(L0,"size_ladder_trend","ladder","default","e5","pearson_r_logsize"); t1=g(L1,"size_ladder_trend","ladder","free","e5","pearson_r_logsize")
    t1e=trend_excl_small(L1,"free","e5"); t1b=trend_excl_small(L1,"free","bm25")
    md+=["## 3. Size: bigger models self-pick more under summarization — but on BOTH scorers (0.5B is invalid)\n",
         f"- #0 paraphrase: e5 self-pick vs log(size) r = **{t0:+.2f}** (flat; residual is an inverted-U, peak ~3B).",
         f"- #1 summarization: e5 r = **{t1:+.2f}** including 0.5B; **{t1e:+.2f}** excluding it.",
         f"- **But excluding 0.5B, BM25 also rises: r = {t1b:+.2f}.** So it is *not* a clean lexical→semantic shift — both",
         "  scorers climb with size; the honest read is bigger models self-pick more, largely lexically.",
         "- qwen2.5:0.5b regurgitates (<2B summarization floor, 0004 Part 8), so any trend *anchored* on it is unsafe — flagged, not headlined.\n"]
    out["size_trend"]={"e5_r_logsize":[t0,t1],"e5_r_excl05b":t1e,"bm25_r_excl05b":t1b}

    # 3b) tone alignment parity
    te0=gci(L0,"tone_alignment","claude_tones","-","e5"); tb0=gci(L0,"tone_alignment","claude_tones","-","bm25"); tr0=gci(L0,"tone_alignment","claude_tones","-","residual")
    te1=gci(L1,"tone_alignment","claude_tones","-","e5"); tb1=gci(L1,"tone_alignment","claude_tones","-","bm25"); tr1=gci(L1,"tone_alignment","claude_tones","-","residual")
    md+=["## 3b. Tone-matching is lexical in BOTH datasets (register alignment; chance ¼)\n",
         "| tone-match self-pick | #0 paraphrase (passage-q) | #1 summarization (recall-q) |",
         "|---|---|---|",
         f"| e5 | {te0[0]:.3f} | {te1[0]:.3f} |",
         f"| bm25 | {tb0[0]:.3f} | {tb1[0]:.3f} |",
         f"| residual (e5−bm25) | **{tr0[0]:+.3f}** [{tr0[1]:+.3f},{tr0[2]:+.3f}] | **{tr1[0]:+.3f}** [{tr1[1]:+.3f},{tr1[2]:+.3f}] |\n",
         "**Read:** deliberately matching a note's register raises self-pick, but **bm25 ≥ e5 in both** —",
         "the semantic embedder *discounts* the match. The residual is near-identical across tasks",
         f"({tr0[0]:+.3f} vs {tr1[0]:+.3f}): manufactured shape is lexical regardless of compression. (Query type",
         "differs — #0 passage-derived, #1 note-recall — so compare the residual sign/size, not the raw rate.)\n"]
    out["tone_alignment"]={"e5":[te0,te1],"bm25":[tb0,tb1],"residual":[tr0,tr1]}

    # 3c) fidelity (M1) — the same-content premise, per author
    fp1=gci(L1,"fidelity","core","free","faithful_rate","pooled")
    frows=[(s,gci(L1,"fidelity","core","free","faithful_rate",s)[0]) for s in ["llama","qwen","gemma","haiku","sonnet"]]
    frows=[(s,v) for s,v in frows if v==v]
    if frows:
        md+=["## 3c. Fidelity gate (M1, Fable-5 blinded) — the same-content premise is weaker for local models\n",
             "| author | #1 faithful rate (free arm) |","|---|---|"]
        md+=[f"| {s} | {v:.3f} |" for s,v in frows]
        md+=[f"| **pooled** | **{fp1[0]:.3f}** |\n",
             "**Read:** under real compression the LOCAL models drift on ~1/4 of summaries (llama/qwen ≈0.73)",
             "while Claude stays high (≈0.95–0.97). This **corrects §6.1's unsupported 'local comparably high'**",
             "and is a caveat on their self-pick: part of a local model's self-recall is recalling its own",
             "*drifted* content. (#0 paraphrase barely compresses, so drift there is minimal — §6.1.)\n"]
        out["fidelity_answersumm"]={"pooled":fp1,"by_author":frows}

    # 3d) authorship (M3) — human vs AI, both datasets
    ae0=gci(L0,"authorship","human_vs_core","default","e5","human_pick"); ab0=gci(L0,"authorship","human_vs_core","default","bm25","human_pick"); ar0=gci(L0,"authorship","human_vs_core","default","residual","human_pick")
    ae1=gci(L1,"authorship","human_vs_core","free","e5","human_pick");    ab1=gci(L1,"authorship","human_vs_core","free","bm25","human_pick");    ar1=gci(L1,"authorship","human_vs_core","free","residual","human_pick")
    md+=["## 3d. Authorship (M3): the human note is preferred lexically, not semantically (both datasets)\n",
         "| human-note pick by human query (chance 0.25) | #0 | #1 |","|---|---|---|",
         f"| e5 | {ae0[0]:.3f} | {ae1[0]:.3f} |",
         f"| bm25 | {ab0[0]:.3f} | {ab1[0]:.3f} |",
         f"| residual | **{ar0[0]:+.3f}** | **{ar1[0]:+.3f}** |\n",
         "**Read:** the human query prefers the human note above chance, but the preference is **lexical**",
         "(bm25 > e5, residual < 0) in both datasets — consistent with §6.2: no *semantic* authorship bonus.\n"]
    out["authorship"]={"e5":[ae0,ae1],"bm25":[ab0,ab1],"residual":[ar0,ar1]}

    # 4) per-fact cross-metric relations (never computed before) — on #1 free
    print("computing per-fact relations on #1 (free)…")
    pf=perfact_selfpick("answersumm","core_local","free"); comp=perfact_compression("answersumm","free")
    fids=[f for (f,_,_,_) in pf if f in comp]
    sp_e=[dict((f,e) for f,e,_,_ in pf)[f] for f in fids]; sp_b=[dict((f,b) for f,_,b,_ in pf)[f] for f in fids]
    cx=[comp[f] for f in fids]
    rho_ce=spearman(cx,sp_e); rho_cb=spearman(cx,sp_b); rho_eb=spearman(sp_e,sp_b)
    md+=["## 4. Per-fact relations (computed here for the first time — #1 free, per fact)\n",
         "| relation | Spearman ρ | reading |",
         "|---|---|---|",
         f"| compression ratio → e5 self-pick | {rho_ce:+.2f} | do harder-compressed facts self-pick more? |",
         f"| compression ratio → bm25 self-pick | {rho_cb:+.2f} | lexical version |",
         f"| e5 self-pick ↔ bm25 self-pick (per fact) | {rho_eb:+.2f} | do both scorers pick the *same* facts' notes? high ρ = one shared (lexical) signal |\n"]
    out["perfact"]={"n":len(fids),"rho_compression_e5":rho_ce,"rho_compression_bm25":rho_cb,"rho_e5_bm25":rho_eb}

    # write
    open(os.path.join(englib.REPO,"results","cross_dataset.md"),"w",encoding="utf-8").write("\n".join(md)+"\n")
    json.dump(out, open(os.path.join(englib.REPO,"results","cross_dataset.json"),"w"), indent=2, default=list)
    print("\n".join(md))
    print("\nsaved -> results/cross_dataset.md + results/cross_dataset.json")

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8",errors="replace"); main()
