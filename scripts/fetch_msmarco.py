"""Rebuild the MS MARCO texts of dataset #0 (corpus/public/) from their identifiers.

  python scripts/fetch_msmarco.py            # passages.jsonl, all the paper needs (~21 MB download)
  python scripts/fetch_msmarco.py --pools    # also distractors.jsonl and hard_negatives.jsonl, only used
                                             # by older scripts (~217 MB download in total)

The repo does not ship these texts, only where each one lives in MS MARCO v1.1 (the *.ids.jsonl files:
query_id + position in that query's passage list) and a SHA-256. This script downloads the dataset at a
pinned revision, picks the texts and checks every hash. A file with a single mismatch is not written.

MS MARCO is provided by Microsoft for non-commercial research purposes only. By downloading it you
accept its terms: https://microsoft.github.io/msmarco/
"""
import hashlib, json, os, sys

PUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "corpus", "public")
REPO_ID, REVISION = "microsoft/ms_marco", "a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a"


def load_split(split, wanted):
    """{query_id: (query, [passage, ...])} for the wanted query ids of one split."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    path = hf_hub_download(REPO_ID, f"v1.1/{split}-00000-of-00001.parquet", repo_type="dataset", revision=REVISION)
    cols = ["query_id", "query", "passages"]
    table = pq.read_table(path, columns=cols)
    return {i: (q, p["passage_text"]) for i, q, p in zip(*(table[c].to_pylist() for c in cols)) if i in wanted}


def main():
    names = ["passages"] + (["distractors", "hard_negatives"] if "--pools" in sys.argv[1:] else [])
    ids = {}
    for n in names:
        with open(os.path.join(PUB, n + ".ids.jsonl"), encoding="utf-8") as f:
            ids[n] = [json.loads(l) for l in f]
    wanted = {}
    for rows in ids.values():
        for r in rows:
            wanted.setdefault(r.get("split", "validation"), set()).add(r["query_id"])
    data = {s: load_split(s, w) for s, w in wanted.items()}
    failed = False
    for n in names:
        out, bad = [], []
        for r in ids[n]:
            query, passages = data[r.get("split", "validation")].get(r["query_id"], ("", []))
            text = passages[r["passage_index"]].strip() if r["passage_index"] < len(passages) else ""
            main_file = n == "passages"      # there the question is kept too, so the hash covers both
            if hashlib.sha256((query + "\n" + text if main_file else text).encode("utf-8")).hexdigest() != r["sha256"]:
                bad.append(r["fact_id" if main_file else "did"])
            out.append({"fact_id": r["fact_id"], "query": query, "passage": text} if main_file else {"did": r["did"], "passage": text})
        if bad:
            print(f"{n}: {len(bad)} texts do not match their hash, file not written: {bad[:10]}"); failed = True
            continue
        with open(os.path.join(PUB, n + ".jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote corpus/public/{n}.jsonl ({len(out)} texts, all hashes match)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
