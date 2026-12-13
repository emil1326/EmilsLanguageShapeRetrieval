"""Robustness pass: a second embedder, a fact-clustered bootstrap, and tie-fair BM25.

  python scripts/robustness.py            # writes results/robustness.jsonl + results/robustness.md

Re-scores every same-content competition of analyze.py (same pinned rosters, same notes, same queries)
and changes one thing at a time:

  1. SECOND EMBEDDER. nomic-embed-text v1.5 (137M, 768-d) through Ollama, with its own task prefixes
     (search_document: / search_query:), next to multilingual-e5-small.
  2. CLUSTERED CIs. A pooled row holds several authors per fact. analyze.py resamples those rows one by
     one; here whole FACTS are resampled, so the rows of one fact stay together. Same point estimates.
  3. TIES. np.argmax gives a BM25 tie to whoever is listed first in the roster. `bm25_fair` gives each
     tied note 1/(number tied) instead. Embedding scores do not tie in practice (identical notes aside).

It never touches results/**/metrics.jsonl. Embeddings are cached in .cache/robustness/ (not in git).
Needs Ollama running with `nomic-embed-text` pulled. CPU is enough.
"""
import os, sys, json, hashlib, urllib.request
sys.path.insert(0, os.path.dirname(__file__)); import englib, analyze as A
import numpy as np

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
CACHE = os.path.join(englib.REPO, ".cache", "robustness"); os.makedirs(CACHE, exist_ok=True)
EMBEDDERS = ("e5", "nomic")
NB = englib.N_BOOT

# ------------------------------------------------------------------ embeddings (cached by text)
def _embed_raw(name, kind, texts):
    if name == "e5":
        pre = "query: " if kind == "q" else "passage: "
        return englib.e5().encode([pre + t for t in texts], normalize_embeddings=True, batch_size=64)
    pre = "search_query: " if kind == "q" else "search_document: "; out = []
    for i in range(0, len(texts), 64):
        body = json.dumps({"model": "nomic-embed-text", "input": [pre + t for t in texts[i:i+64]]}).encode()
        req = urllib.request.Request(OLLAMA + "/api/embed", data=body, headers={"Content-Type": "application/json"})
        out += json.load(urllib.request.urlopen(req, timeout=600))["embeddings"]
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)

class Emb:
    def __init__(s, name): s.name = name; s.mem = {}
    def fill(s, kind, texts):
        texts = sorted(set(texts)); h = hashlib.sha256("\0".join(texts).encode()).hexdigest()[:16]
        p = os.path.join(CACHE, f"{s.name}_{kind}_{h}.npy")
        if os.path.exists(p): v = np.load(p)
        else:
            print(f"  embedding {len(texts)} texts ({s.name}/{kind})", flush=True); v = _embed_raw(s.name, kind, texts); np.save(p, v)
        for t, x in zip(texts, v): s.mem[(kind, t)] = x
    def __call__(s, kind, t): return s.mem[(kind, t)]

# ------------------------------------------------------------------ competitions
# a trial = (fact_id, subject, [competing notes], index of the own/target note, query)
def trials_self(ds, roster, arm, keep=None):
    au = A.ROSTERS[ds][roster]; N, R = A.load_nr(ds, arm, au)
    for f in englib.facts(ds):
        notes = [N.get(a, {}).get(f) for a in au]
        if any(x is None for x in notes) or (keep and not keep(f, au)): continue
        for i, a in enumerate(au):
            q = R.get(a, {}).get(f)
            if q is not None: yield f, A.LAB.get(a, a), notes, i, q

def trials_tone(ds):
    tones = A.ROSTERS[ds]["tones"]
    for a in A.ROSTERS[ds]["claude"]:
        N = {t: A._tone_note(ds, a, t) for t in tones}; Q = {t: A._tone_query(ds, a, t) for t in tones}
        for f in englib.facts(ds):
            notes = [N[t].get(f) for t in tones]
            if any(x is None for x in notes): continue
            for i, t in enumerate(tones):
                if Q[t].get(f) is not None: yield f, t, notes, i, Q[t][f]

def trials_author(ds):
    arm = "default" if ds in englib.BASELINE else "free"; ai = A.ROSTERS[ds]["core_local"]
    HN, HQ = A._human_note(ds), A._human_query(ds); N, _ = A.load_nr(ds, arm, ai)
    for f in englib.facts(ds):
        notes = [HN.get(f)] + [N.get(a, {}).get(f) for a in ai]
        if HQ.get(f) and not any(x is None for x in notes): yield f, "human_pick", notes, 0, HQ[f]

def trials_passage(ds, roster):
    """Control: the query is written from the shared SOURCE, not from the author's own note (#0 only)."""
    au = A.ROSTERS[ds][roster]; N, _ = A.load_nr(ds, "default", au); Q = {}
    for fn in ("queries.jsonl", "local_queries.jsonl"):
        for r in englib.load(ds, fn):
            if r.get("condition") == "default" and r["author"] in au: Q[(r["author"], r["fact_id"])] = r["text"]
    for f in englib.facts(ds):
        notes = [N.get(a, {}).get(f) for a in au]
        if any(x is None for x in notes): continue
        for i, a in enumerate(au):
            if (a, f) in Q: yield f, A.LAB.get(a, a), notes, i, Q[(a, f)]

def battery():
    fr = englib.jl(os.path.join(englib.results_root("answersumm"), "fidelity.jsonl"))
    ok = {(r["fact_id"], r["author"]): r["faithful"] for r in fr}
    clean = lambda f, au: all(ok.get((f, a), True) for a in au)
    for ds in ("msmarco", "answersumm"):
        for arm in A.ROSTERS[ds]["arms"]:
            for ro in ("core_local", "claude", "all"): yield ds, "self_recall", ro, arm, list(trials_self(ds, ro, arm))
            yield ds, "size_ladder", "ladder", arm, list(trials_self(ds, "ladder", arm))
        if ds == "answersumm": yield ds, "self_recall_gated", "core_local", "free", list(trials_self(ds, "core_local", "free", clean))
        else:
            for ro in ("claude", "core_local"): yield ds, "passage_query_control", ro, "default", list(trials_passage(ds, ro))
        yield ds, "tone_alignment", "claude_tones", "-", list(trials_tone(ds))
        yield ds, "authorship", "human_vs_core", A.ROSTERS[ds]["arms"][0], list(trials_author(ds))

# ------------------------------------------------------------------ statistics
def cluster_ci(facts, x, seed=None):
    """Percentile CI, resampling facts (clusters). Ratio estimator, so uneven clusters are fine."""
    _, idx = np.unique(facts, return_inverse=True); n = idx.max() + 1
    s = np.bincount(idx, weights=x, minlength=n); c = np.bincount(idx, minlength=n)
    rng = np.random.default_rng(seed if seed is not None else englib.boot_seed()); d = []
    for _ in range(NB // 500):
        w = rng.integers(0, n, size=(500, n)); d.append(s[w].sum(1) / c[w].sum(1))
    lo, hi = np.percentile(np.concatenate(d), [2.5, 97.5]); return float(np.mean(x)), float(lo), float(hi)

def _boot_mean(F, x, facts, w):
    """Bootstrap means of x for a given matrix w of resampled fact indices (into `facts`)."""
    pos = {f: i for i, f in enumerate(facts)}; idx = np.array([pos[f] for f in F])
    s = np.bincount(idx, weights=x, minlength=len(facts)); c = np.bincount(idx, minlength=len(facts))
    return s[w].sum(1) / c[w].sum(1)

def contrast(a, b, paired):
    """mean(b) - mean(a) with a fact-clustered CI. paired: both sides resample the SAME facts."""
    rng = np.random.default_rng(englib.boot_seed()); (Fa, xa), (Fb, xb) = a, b
    if paired:
        facts = sorted(set(Fa) & set(Fb)); ma, mb = np.isin(Fa, facts), np.isin(Fb, facts); Fa, xa, Fb, xb = Fa[ma], xa[ma], Fb[mb], xb[mb]
        w = rng.integers(0, len(facts), size=(NB, len(facts))); d = _boot_mean(Fb, xb, facts, w) - _boot_mean(Fa, xa, facts, w)
    else:
        fa, fb = sorted(set(Fa)), sorted(set(Fb))
        d = _boot_mean(Fb, xb, fb, rng.integers(0, len(fb), size=(NB, len(fb)))) - _boot_mean(Fa, xa, fa, rng.integers(0, len(fa), size=(NB, len(fa))))
    lo, hi = np.percentile(d, [2.5, 97.5]); return float(xb.mean() - xa.mean()), float(lo), float(hi)

def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    B = list(battery()); E = {n: Emb(n) for n in EMBEDDERS}
    for n in EMBEDDERS:
        E[n].fill("p", [t for b in B for tr in b[4] for t in tr[2]]); E[n].fill("q", [tr[4] for b in B for tr in b[4]])
    rows = []; tie_log = []; V = {}
    for ds, metric, ro, arm, T in B:
        if not T: print("no data", ds, metric, ro, arm); continue
        K = len(T[0][2]); S = {k: [] for k in ("e5", "nomic", "bm25", "bm25_fair")}; F = []; U = []; ties = 0; bmc = {}
        for f, sub, notes, i, q in T:
            F.append(f); U.append(sub); key = tuple(notes)
            if key not in bmc: bmc[key] = englib.BM25([englib.tok(t) for t in notes])
            b = bmc[key].scores(englib.tok(q)); top = np.flatnonzero(b >= b.max() - 1e-12)
            S["bm25"].append(float(int(np.argmax(b)) == i)); S["bm25_fair"].append(1 / len(top) if i in top else 0.0); ties += len(top) > 1
            for n in EMBEDDERS:
                S[n].append(float(int(np.argmax(np.array([E[n]("p", t) for t in notes]) @ E[n]("q", q))) == i))
        F = np.array(F); U = np.array(U); S = {k: np.array(v) for k, v in S.items()}
        for n in EMBEDDERS:
            S["res_" + n] = S[n] - S["bm25"]; S["res_" + n + "_fair"] = S[n] - S["bm25_fair"]
        tie_log.append((ds, metric, ro, arm, ties, len(T))); V[(ds, metric, ro, arm)] = (F, U, S)
        for sub in ["pooled"] + sorted(set(U)):
            m = np.ones(len(U), bool) if sub == "pooled" else U == sub
            for sc, v in S.items():
                val, lo, hi = cluster_ci(F[m], v[m])
                rows.append(dict(dataset=ds, metric=metric, roster=ro, arm=arm, K=K, chance=round(1 / K, 4), scorer=sc, subject=sub,
                                 value=round(val, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), n=int(m.sum()), n_facts=len(set(F[m])), ci="fact-clustered bootstrap, 10k"))
    # direct contrasts: "significant here, not there" is not a test of the difference
    def pick(k, sub, sc):
        F, U, S = V[k]; m = np.ones(len(U), bool) if sub == "pooled" else U == sub; return F[m], S[sc][m]
    con = []
    P = lambda ro: ("msmarco", "self_recall", ro, "default"); Fr = lambda ro: ("answersumm", "self_recall", ro, "free"); Ct = lambda ro: ("answersumm", "self_recall", ro, "ctrl")
    G = ("answersumm", "self_recall_gated", "core_local", "free")
    plan = [(f"{ro}/{sub}", lab, a(ro), b(ro), pr) for ro, subs in (("core_local", ["pooled"]), ("all", ["pooled", "qwen", "llama"])) for sub in subs
            for lab, a, b, pr in (("free - paraphrase", P, Fr, False), ("ctrl - paraphrase", P, Ct, False), ("free - ctrl", Ct, Fr, True))]
    plan.append(("core_local/pooled", "gated free - paraphrase", P("core_local"), G, False))
    for who, lab, ka, kb, pr in plan:
        sub = who.split("/")[1]
        for sc in ("e5", "nomic", "bm25", "res_e5", "res_nomic"):
            v, lo, hi = contrast(pick(ka, sub, sc), pick(kb, sub, sc), pr); con.append((who, lab, sc, v, lo, hi))
            rows.append(dict(dataset="contrast", metric=lab, roster=who.split("/")[0], arm="-", K=len(A.ROSTERS["msmarco"][who.split("/")[0]]), chance=None, scorer=sc, subject=sub,
                             value=round(v, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), n=None, n_facts=None, ci="fact-clustered bootstrap, 10k, " + ("paired" if pr else "independent")))
    trend = []
    for k in V:
        if k[1] != "size_ladder": continue
        F, U, S = V[k]; sz = [(A.LADDER_SIZE[u], u) for u in set(U)]; sz.sort()
        for sc in ("e5", "nomic", "bm25"):
            y = [S[sc][U == u].mean() for _, u in sz]; x = np.log([z for z, _ in sz])
            trend.append((k[0], k[3], sc, float(np.corrcoef(x, y)[0, 1]), float(np.corrcoef(x[1:], y[1:])[0, 1])))
    res = englib.results_root("msmarco")
    with open(os.path.join(res, "robustness.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = {(r["dataset"], r["metric"], r["roster"], r["arm"], r["scorer"], r["subject"]): r for r in rows}
    c = lambda *k: "{value:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}]".format(**L[k]); p = lambda *k: "{value:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]".format(**L[k])
    md = ["# Robustness: second embedder, fact-clustered CIs, tie-fair BM25", "",
          "Generated by `scripts/robustness.py`. Same notes, queries and rosters as `analyze.py`. Residual = embedder − BM25.",
          "`fair` splits BM25 ties evenly; the plain column gives a tie to the first author in the roster, as the ledger does.", "",
          "## Pooled", "", "| dataset · metric · roster · arm | K | e5 | nomic | BM25 | BM25 fair | e5 residual | nomic residual | e5 residual (fair) | nomic residual (fair) |", "|" + "---|" * 10]
    keys = [(r["dataset"], r["metric"], r["roster"], r["arm"]) for r in rows if r["subject"] == "pooled" and r["scorer"] == "e5" and r["dataset"] != "contrast"]
    for k in keys:
        md.append(f"| {' · '.join(k)} | {L[k + ('e5', 'pooled')]['K']} | " + " | ".join([p(*k, s, "pooled") for s in ("e5", "nomic", "bm25", "bm25_fair")] + [c(*k, s, "pooled") for s in ("res_e5", "res_nomic", "res_e5_fair", "res_nomic_fair")]) + " |")
    md += ["", "## Per subject: residuals", "", "| dataset · metric · roster · arm | subject | e5 residual | nomic residual | e5 residual (fair) | nomic residual (fair) |", "|" + "---|" * 6]
    for r in rows:
        if r["scorer"] == "e5" and r["subject"] != "pooled" and r["dataset"] != "contrast":
            k = (r["dataset"], r["metric"], r["roster"], r["arm"]); md.append(f"| {' · '.join(k)} | {r['subject']} | " + " | ".join(c(*k, s, r["subject"]) for s in ("res_e5", "res_nomic", "res_e5_fair", "res_nomic_fair")) + " |")
    md += ["", "## BM25 ties for first place", "", "| dataset · metric · roster · arm | tied trials | trials |", "|---|---:|---:|"] + [f"| {' · '.join(t[:4])} | {t[4]} | {t[5]} |" for t in tie_log]
    md += ["", "## Direct contrasts", "", "Free - ctrl is paired by fact; contrasts against the paraphrase set are between independent facts.", "",
           "| roster/subject | contrast | e5 | nomic | BM25 | e5 residual | nomic residual |", "|" + "---|" * 7]
    for who, lab, *_ in plan:
        g = {sc: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" for w, l, sc, v, lo, hi in con if (w, l) == (who, lab)}
        md.append(f"| {who} | {lab} | " + " | ".join(g[x] for x in ("e5", "nomic", "bm25", "res_e5", "res_nomic")) + " |")
    md += ["", "## Size trend: Pearson r of self-pick vs log(params)", "", "Five points at most: descriptive only.", "", "| dataset | arm | scorer | r, all sizes | r, without 0.5B |", "|---|---|---|---:|---:|"]
    md += [f"| {d} | {a} | {sc} | {r:+.2f} | {r2:+.2f} |" for d, a, sc, r, r2 in trend]
    open(os.path.join(res, "robustness.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n"); print("\n".join(md))

if __name__ == "__main__": main()
