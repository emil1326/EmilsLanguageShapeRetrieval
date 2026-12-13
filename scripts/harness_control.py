"""Harness control: do the Claude results change when the notes come from the bare API instead of Claude Code?

  python scripts/harness_control.py       # writes results/harness_control.jsonl + results/harness_control.md

Same facts, prompts and model versions; corpus/claude_api/ replaces the Claude notes and recall queries
(see gen_claude_api.py). Scoring, embedders and the fact-clustered bootstrap come from robustness.py.
Only facts that have all notes in BOTH versions are used, and differences are paired by fact.
Needs Ollama running with `nomic-embed-text` pulled. CPU is enough.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import englib, analyze as A, robustness as R
import numpy as np

API = os.path.join(englib.REPO, "corpus", "claude_api")
ARMS = [("msmarco", "default"), ("answersumm", "free"), ("answersumm", "ctrl")]
SC = ("e5", "nomic", "bm25", "res_e5", "res_nomic")


def api_nr(ds, arm):
    N, Q = {}, {}
    for kind, D in (("notes", N), ("recall", Q)):
        for r in englib.jl(os.path.join(API, f"{ds}_{kind}.jsonl")):
            if r["condition"] == arm: D.setdefault(r["author"], {})[r["fact_id"]] = r["text"]
    return N, Q


def versions(ds, arm, roster):
    """{version: (notes, queries)}; the local authors of roster `all` are the same in both."""
    au = A.ROSTERS[ds][roster]; N, Q = A.load_nr(ds, arm, au); an, aq = api_nr(ds, arm)
    return au, {"claude_code": (N, Q), "api": ({a: an.get(a, {}) if a in A.ROSTERS[ds]["claude"] else N[a] for a in au},
                                                {a: aq.get(a, {}) if a in A.ROSTERS[ds]["claude"] else Q[a] for a in au})}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); E = {n: R.Emb(n) for n in R.EMBEDDERS}; jobs = []
    for ds, arm in ARMS:
        for ro in ("claude", "all"):
            au, V = versions(ds, arm, ro)
            facts = [f for f in englib.facts(ds) if all(f in V[v][k].get(a, {}) for v in V for k in (0, 1) for a in au)]
            for v, (N, Q) in V.items(): jobs.append((ds, arm, ro, v, [(f, a, [N[b][f] for b in au], i, Q[a][f]) for f in facts for i, a in enumerate(au)]))
    for n in E: E[n].fill("p", [t for j in jobs for tr in j[4] for t in tr[2]]); E[n].fill("q", [tr[4] for j in jobs for tr in j[4]])
    res, rows = {}, []
    for ds, arm, ro, v, T in jobs:
        S = {k: [] for k in ("e5", "nomic", "bm25")}
        for f, a, notes, i, q in T:
            S["bm25"].append(float(int(np.argmax(englib.BM25([englib.tok(t) for t in notes]).scores(englib.tok(q)))) == i))
            for n in E: S[n].append(float(int(np.argmax(np.array([E[n]("p", t) for t in notes]) @ E[n]("q", q))) == i))
        S = {k: np.array(x) for k, x in S.items()}; S["res_e5"], S["res_nomic"] = S["e5"] - S["bm25"], S["nomic"] - S["bm25"]
        res[(ds, arm, ro, v)] = (np.array([t[0] for t in T]), np.array([t[1] for t in T]), S)
    def emit(ds, arm, ro, sub, v, sc, t, n): rows.append(dict(dataset=ds, arm=arm, roster=ro, subject=sub, version=v, scorer=sc, value=round(t[0], 4), ci_lo=round(t[1], 4), ci_hi=round(t[2], 4), n_facts=n))
    for ds, arm in ARMS:
        for ro in ("claude", "all"):
            F, U, C = res[(ds, arm, ro, "claude_code")]; P = res[(ds, arm, ro, "api")][2]; cl = A.ROSTERS[ds]["claude"]
            subs = {"pooled": np.ones(len(U), bool)} if ro == "claude" else {"claude authors": np.isin(U, cl), "local authors": ~np.isin(U, cl)}
            if ro == "claude": subs.update({a: U == a for a in cl})
            for sub, m in subs.items():
                for sc in SC:
                    n = len(set(F[m])); emit(ds, arm, ro, sub, "claude_code", sc, R.cluster_ci(F[m], C[sc][m]), n); emit(ds, arm, ro, sub, "api", sc, R.cluster_ci(F[m], P[sc][m]), n)
                    emit(ds, arm, ro, sub, "api - claude_code", sc, R.contrast((F[m], C[sc][m]), (F[m], P[sc][m]), True), n)
    # ---- style distance between the Claude models, length, note-to-query overlap. z-basis = committed corpus, as in analyze.py
    style = []
    for ds, arm in (("msmarco", "default"), ("answersumm", "free")):
        cl, lo = A.ROSTERS[ds]["claude"], A.ROSTERS[ds]["core_local"]; base = []
        for c in [arm] + A.ROSTERS[ds]["tones"]: base += [A._feats(t) for a in cl for t in A.load_nr(ds, c, [a])[0].get(a, {}).values()]
        base += [A._feats(t) for a in lo for t in A.load_nr(ds, arm, [a])[0].get(a, {}).values()]; X = np.array(base); mu, sd = X.mean(0), X.std(0) + 1e-9
        _, V = versions(ds, arm, "claude"); z = lambda t: (A._feats(t) - mu) / sd
        facts = [f for f in englib.facts(ds) if all(f in V[v][0].get(a, {}) for v in V for a in cl)]; d = {}
        for v, (N, _q) in V.items(): d[v] = np.array([np.mean([np.linalg.norm(z(N[cl[i]][f]) - z(N[cl[j]][f])) for i in range(3) for j in range(i + 1, 3)]) for f in facts])
        L = A.load_nr(ds, arm, lo)[0]; lf = [f for f in facts if all(f in L[a] for a in lo)]
        d["local"] = np.array([np.mean([np.linalg.norm(z(L[lo[i]][f]) - z(L[lo[j]][f])) for i in range(3) for j in range(i + 1, 3)]) for f in lf])
        F = np.array(facts); t = R.contrast((F, d["claude_code"]), (F, d["api"]), True)
        style.append((ds, arm, d, t, len(facts)))
        for v in ("claude_code", "api"): emit(ds, arm, "claude", "style distance", v, "z_distance", R.cluster_ci(F, d[v]), len(facts))
        emit(ds, arm, "claude", "style distance", "api - claude_code", "z_distance", t, len(facts))
        emit(ds, arm, "core_local", "style distance", "local models", "z_distance", R.cluster_ci(np.array(lf), d["local"]), len(lf))
    words = []
    for ds, arm in ARMS:
        _, V = versions(ds, arm, "claude")
        for a in A.ROSTERS[ds]["claude"]:
            n = {v: V[v][0].get(a, {}) for v in V}; q = {v: V[v][1].get(a, {}) for v in V}; f = sorted(set(n["api"]) & set(n["claude_code"]))
            ov = lambda v: np.mean([len(set(englib.tok(q[v][x])) & set(englib.tok(n[v][x]))) / len(set(englib.tok(q[v][x]))) for x in f if x in q[v]])
            words.append((ds, arm, a, *(np.mean([len(n[v][x].split()) for x in f]) for v in ("claude_code", "api")), *(ov(v) for v in ("claude_code", "api"))))
    out = englib.results_root("msmarco")
    with open(os.path.join(out, "harness_control.jsonl"), "w", encoding="utf-8", newline="\n") as fh: fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    G = {(r["dataset"], r["arm"], r["roster"], r["subject"], r["version"], r["scorer"]): r for r in rows}
    c = lambda *k: "{value:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}]".format(**G[k]); man = json.load(open(os.path.join(API, "manifest.json"), encoding="utf-8"))
    md = ["# Harness control: Claude Code notes vs bare API notes", "", "Generated by `scripts/harness_control.py`. Same prompts and model versions, no system prompt and no tools on the API side.",
          f"API notes generated {man['generated']}, temperature {man['temperature']}. Residual = embedder − BM25. Differences are API − Claude Code, paired by fact, fact-clustered bootstrap.", ""]
    for title, ro in (("Claude authors only (K = 3)", "claude"), ("Six authors (K = 6): the local notes are the same in both versions", "all")):
        md += [f"## {title}", "", "| task · arm | subject | facts | e5 residual, Claude Code | e5 residual, API | difference | nomic residual, Claude Code | nomic residual, API | difference |", "|" + "---|" * 9]
        for ds, arm in ARMS:
            for sub in dict.fromkeys(r["subject"] for r in rows if (r["dataset"], r["arm"], r["roster"]) == (ds, arm, ro) and r["scorer"] == "e5"):
                k = (ds, arm, ro, sub); md.append(f"| {ds} · {arm} | {sub} | {G[k + ('api', 'e5')]['n_facts']} | " + " | ".join(c(*k, v, s) for s in ("res_e5", "res_nomic") for v in ("claude_code", "api", "api - claude_code")) + " |")
        md.append("")
    md += ["## Self-pick rates, Claude authors only (chance 0.333)", "", "| task · arm | version | e5 | nomic | BM25 |", "|---|---|---|---|---|"]
    md += [f"| {ds} · {arm} | {v} | " + " | ".join(c(ds, arm, "claude", "pooled", v, s) for s in ("e5", "nomic", "bm25")) + " |" for ds, arm in ARMS for v in ("claude_code", "api", "api - claude_code")]
    md += ["", "## Style distance between authors", "", "| task · arm | Claude, Claude Code | Claude, API | difference | local models |", "|---|---|---|---|---|"]
    md += [f"| {ds} · {arm} | {d['claude_code'].mean():.2f} | {d['api'].mean():.2f} | {t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}] | {d['local'].mean():.2f} |" for ds, arm, d, t, n in style]
    md += ["", "## Length and overlap", "", "Query overlap = share of the recall query's words that appear in its own note.", "", "| task · arm | author | words, Claude Code | words, API | query overlap, Claude Code | query overlap, API |", "|---|---|---:|---:|---:|---:|"]
    md += [f"| {w[0]} · {w[1]} | {w[2]} | {w[3]:.1f} | {w[4]:.1f} | {w[5]:.2f} | {w[6]:.2f} |" for w in words]
    open(os.path.join(out, "harness_control.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": main()
