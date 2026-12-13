"""Rebuild corpus/public/passages.jsonl from MS MARCO (dataset #0).

  python scripts/fetch_msmarco.py            # downloads ~21 MB from Hugging Face, once

The repo does not ship the 150 source passages, only where each one lives in MS MARCO v1.1
(corpus/public/passages.ids.jsonl: query_id + position in that query's passage list) and a SHA-256
of its text. This script downloads the validation split at a pinned revision, picks the 150 passages
and their questions, checks every hash, and writes passages.jsonl. It stops without writing anything
if one of them does not match.

MS MARCO is provided by Microsoft for non-commercial research purposes only. By downloading it you
accept its terms: https://microsoft.github.io/msmarco/
"""
import hashlib, json, os, sys

PUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "corpus", "public")
REPO_ID, REVISION = "microsoft/ms_marco", "a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a"
SPLIT = "v1.1/validation-00000-of-00001.parquet"


def main():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    with open(os.path.join(PUB, "passages.ids.jsonl"), encoding="utf-8") as f:
        ids = [json.loads(l) for l in f]
    table = pq.read_table(hf_hub_download(REPO_ID, SPLIT, repo_type="dataset", revision=REVISION),
                          columns=["query_id", "query", "passages"])
    want = {r["query_id"] for r in ids}
    rows = {q: (text, p["passage_text"]) for q, text, p in
            zip(*(table[c].to_pylist() for c in ("query_id", "query", "passages"))) if q in want}
    out, bad = [], []
    for r in ids:
        query, passages = rows.get(r["query_id"], ("", []))
        text = passages[r["passage_index"]].strip() if r["passage_index"] < len(passages) else ""
        if hashlib.sha256((query + "\n" + text).encode("utf-8")).hexdigest() != r["sha256"]:
            bad.append(r["fact_id"])
        out.append({"fact_id": r["fact_id"], "query": query, "passage": text})
    if bad:
        sys.exit(f"{len(bad)} passages do not match their hash, nothing written: {bad[:10]}")
    with open(os.path.join(PUB, "passages.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote corpus/public/passages.jsonl ({len(out)} passages, all hashes match)")


if __name__ == "__main__":
    main()
