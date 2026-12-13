"""Ingest the answersumm-fidelity workflow return(s) into results/answersumm/fidelity.jsonl (M1).

  python scripts/ingest_fidelity_wf.py <return1.json> [<return2.json> ...]
Each return = {authors:[...5...], results:[{fid, verdicts:[{faithful,issue} x5]}]}. Writes rows
{fact_id, author, faithful, issue} (author recovered from fixed slot order). Idempotent per
(fact_id,author). Prints per-author faithful rate. analyze.py `fidelity` reads this file -> ledger.
"""
import json, os, sys
OUT = r"G:\CodeRepos\VSCode\Perso\EmilsExperiments\EmilsLanguageShapeRetrieval\results\answersumm\fidelity.jsonl"
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
have = {(r["fact_id"], r["author"]) for r in jl(OUT)}
rows = []
for path in sys.argv[1:]:
    d = json.load(open(path, encoding="utf-8"))
    authors = d["authors"]
    for res in d["results"]:
        fid, verdicts = res["fid"], res.get("verdicts", [])
        for a, v in zip(authors, verdicts):
            if (fid, a) not in have:
                rows.append({"fact_id": fid, "author": a, "faithful": bool(v.get("faithful")), "issue": (v.get("issue") or "").strip()})
                have.add((fid, a))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "a", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
allrows = jl(OUT)
from collections import defaultdict
agg = defaultdict(lambda: [0, 0])
for r in allrows: agg[r["author"]][0] += int(r["faithful"]); agg[r["author"]][1] += 1
print(f"appended {len(rows)} verdicts -> fidelity.jsonl ({len(allrows)} total)")
for a, (ok, n) in sorted(agg.items()): print(f"  {a:14} {ok}/{n} faithful ({ok/max(1,n):.3f})")
