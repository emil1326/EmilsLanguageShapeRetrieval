"""Newer Claude models on the same tasks: Opus 5.5, Sonnet 5.5, Haiku 5.5 and Fable 5.2, through the bare API.

  python scripts/newer_models.py          # writes results/newer_models.jsonl + results/newer_models.md

Three competitions per task and arm, all scored as in robustness.py (e5, nomic, BM25, fact-clustered bootstrap):
  - previous tier: Opus 4.8, Sonnet 5, Haiku 4.5 (API notes, K = 3)
  - newer tier:    Opus 5.5, Sonnet 5.5, Haiku 5.5 (K = 3). Same prompts and effort, so the difference is the model
  - newer tier + Fable 5.2 (K = 4)
Needs corpus/claude_api/ (gen_claude_api.py) and Ollama with `nomic-embed-text`.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import englib, analyze as A, robustness as R, harness_control as H
import numpy as np

ROSTERS = {"previous": ["opus", "sonnet", "haiku"], "newer": ["opus55", "sonnet55", "haiku55"], "newer + fable": ["opus55", "sonnet55", "haiku55", "fable52"]}
LAB = {"opus": "Opus 4.8", "sonnet": "Sonnet 5", "haiku": "Haiku 4.5", "opus55": "Opus 5.5", "sonnet55": "Sonnet 5.5", "haiku55": "Haiku 5.5", "fable52": "Fable 5.2"}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); E = {n: R.Emb(n) for n in R.EMBEDDERS}; jobs, missing = [], []
    for ds, arm in H.ARMS:
        N, Q = H.api_nr(ds, arm); every = ROSTERS["previous"] + ROSTERS["newer + fable"]
        facts = [f for f in englib.facts(ds) if all(f in D.get(a, {}) for D in (N, Q) for a in every)]   # same facts for every roster
        missing += [f"{ds} · {arm} · {LAB[a]}: {n} missing" for a in every if (n := sum(f not in N.get(a, {}) or f not in Q.get(a, {}) for f in englib.facts(ds)))]
        for ro, au in ROSTERS.items(): jobs.append((ds, arm, ro, [(f, a, [N[b][f] for b in au], i, Q[a][f]) for f in facts for i, a in enumerate(au)]))
    for n in E: E[n].fill("p", [t for j in jobs for tr in j[3] for t in tr[2]]); E[n].fill("q", [tr[4] for j in jobs for tr in j[3]])
    rows, res = [], {}
    def emit(ds, arm, ro, sub, sc, t, n): rows.append(dict(dataset=ds, arm=arm, roster=ro, subject=sub, scorer=sc, value=round(t[0], 4), ci_lo=round(t[1], 4), ci_hi=round(t[2], 4), n_facts=n))
    for ds, arm, ro, T in jobs:
        S = {k: [] for k in ("e5", "nomic", "bm25")}
        for f, a, notes, i, q in T:
            S["bm25"].append(float(int(np.argmax(englib.BM25([englib.tok(t) for t in notes]).scores(englib.tok(q)))) == i))
            for n in E: S[n].append(float(int(np.argmax(np.array([E[n]("p", t) for t in notes]) @ E[n]("q", q))) == i))
        S = {k: np.array(x) for k, x in S.items()}; S["res_e5"], S["res_nomic"] = S["e5"] - S["bm25"], S["nomic"] - S["bm25"]
        F, U = np.array([t[0] for t in T]), np.array([t[1] for t in T]); res[(ds, arm, ro)] = (F, S)
        for sub in ["pooled"] + ROSTERS[ro]:
            m = np.ones(len(U), bool) if sub == "pooled" else U == sub
            for sc in H.SC: emit(ds, arm, ro, LAB.get(sub, sub), sc, R.cluster_ci(F[m], S[sc][m]), len(set(F)))
    for ds, arm in H.ARMS:
        (Fa, a), (Fb, b) = res[(ds, arm, "previous")], res[(ds, arm, "newer")]
        for sc in H.SC: emit(ds, arm, "newer - previous", "pooled", sc, R.contrast((Fa, a[sc]), (Fb, b[sc]), True), len(set(Fa)))
    # ---- style distance inside each tier, z-basis = committed corpus as in analyze.py; length; query overlap
    style, words = [], []
    src = {("msmarco", "default"): {r["fact_id"]: r["passage"] for r in englib.load("msmarco", "passages.jsonl")},
           ("answersumm", "free"): {r["fact_id"]: r["source_text"] for r in englib.load("answersumm", "sources.jsonl")},
           ("answersumm", "ctrl"): {r["fact_id"]: r["key_points"] for r in englib.load("answersumm", "keypoints.jsonl")}}
    def copied(note, source):
        """Share of the note's four-word sequences that are in the source word for word."""
        g = lambda t: [tuple(t[i:i + 4]) for i in range(len(t) - 3)]; n, o = g(englib.tok(note)), set(g(englib.tok(source)))
        return sum(x in o for x in n) / len(n) if n else 0.0
    for ds, arm in H.ARMS:
        N, Q = H.api_nr(ds, arm); facts = sorted(set(res[(ds, arm, "newer")][0])); z0 = None
        if arm != "ctrl":
            cl, lo = A.ROSTERS[ds]["claude"], A.ROSTERS[ds]["core_local"]; base = []
            for c in [arm] + A.ROSTERS[ds]["tones"]: base += [A._feats(t) for a in cl for t in A.load_nr(ds, c, [a])[0].get(a, {}).values()]
            base += [A._feats(t) for a in lo for t in A.load_nr(ds, arm, [a])[0].get(a, {}).values()]; X = np.array(base); mu, sd = X.mean(0), X.std(0) + 1e-9
            z = {(a, f): (A._feats(N[a][f]) - mu) / sd for a in LAB for f in facts}; d = {}
            for ro in ("previous", "newer"):
                au = ROSTERS[ro]; d[ro] = np.array([np.mean([np.linalg.norm(z[(au[i], f)] - z[(au[j], f)]) for i in range(3) for j in range(i + 1, 3)]) for f in facts])
            t = R.contrast((np.array(facts), d["previous"]), (np.array(facts), d["newer"]), True); style.append((ds, arm, d["previous"].mean(), d["newer"].mean(), t)); emit(ds, arm, "newer - previous", "style distance", "z_distance", t, len(facts))
        for a in LAB:
            ov = np.mean([len(set(englib.tok(Q[a][f])) & set(englib.tok(N[a][f]))) / len(set(englib.tok(Q[a][f]))) for f in facts])
            words.append((ds, arm, LAB[a], np.mean([len(N[a][f].split()) for f in facts]), np.mean([len(Q[a][f].split()) for f in facts]), ov, np.mean([copied(N[a][f], src[(ds, arm)][f]) for f in facts])))
    out = englib.results_root("msmarco")
    with open(os.path.join(out, "newer_models.jsonl"), "w", encoding="utf-8", newline="\n") as fh: fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    G = {(r["dataset"], r["arm"], r["roster"], r["subject"], r["scorer"]): r for r in rows}
    c = lambda *k: "{value:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}]".format(**G[k]); p = lambda *k: "{value:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]".format(**G[k])
    md = ["# Newer Claude models", "", "Generated by `scripts/newer_models.py`. All notes come from the bare API, no system prompt and no tools. Residual = embedder − BM25.",
          "Every roster uses the same facts. Chance is 0.333 for K = 3 and 0.25 for K = 4.", "", "Missing answers: " + ("; ".join(missing) if missing else "none") + ".", "",
          "## Pooled", "", "| task · arm | roster | facts | e5 | nomic | BM25 | e5 residual | nomic residual |", "|" + "---|" * 8]
    for ds, arm in H.ARMS:
        for ro in (*ROSTERS, "newer - previous"):
            k = (ds, arm, ro, "pooled"); g = c if ro == "newer - previous" else p
            md.append(f"| {ds} · {arm} | {ro} | {G[k + ('e5',)]['n_facts']} | " + " | ".join(g(*k, s) for s in ("e5", "nomic", "bm25")) + " | " + " | ".join(c(*k, s) for s in ("res_e5", "res_nomic")) + " |")
    md += ["", "## Per model: residuals", "", "| task · arm | roster | model | e5 self-pick | BM25 self-pick | e5 residual | nomic residual |", "|" + "---|" * 7]
    for ds, arm in H.ARMS:
        for ro, au in ROSTERS.items():
            for a in au: k = (ds, arm, ro, LAB[a]); md.append(f"| {ds} · {arm} | {ro} | {LAB[a]} | {p(*k, 'e5')} | {p(*k, 'bm25')} | {c(*k, 'res_e5')} | {c(*k, 'res_nomic')} |")
    md += ["", "## Style distance inside each tier", "", "| task · arm | previous | newer | difference |", "|---|---:|---:|---|"]
    md += [f"| {ds} · {arm} | {x:.2f} | {y:.2f} | {t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}] |" for ds, arm, x, y, t in style]
    md += ["", "## Length and overlap", "", "Query overlap = share of the recall query's words that appear in its own note.",
           "Copied = share of the note's four-word sequences found word for word in the source (in the key points for ctrl).", "", "| task · arm | model | words per note | words per query | query overlap | copied |", "|---|---|---:|---:|---:|---:|"]
    md += [f"| {w[0]} · {w[1]} | {w[2]} | {w[3]:.1f} | {w[4]:.1f} | {w[5]:.2f} | {w[6]:.2f} |" for w in words]
    open(os.path.join(out, "newer_models.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": main()
