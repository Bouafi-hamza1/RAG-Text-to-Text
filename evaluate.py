"""Retrieval evaluation (hit@k, MRR) on a JSONL file you provide.

Each line: {"question": "...", "source": "expected_file.txt"}
Usage: python evaluate.py --docs data/sample_docs --eval my_eval.jsonl
"""
import argparse
import json

from rag import RAGPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    rag = RAGPipeline(k=a.k)
    rag.ingest_dir(a.docs)
    hits, rr, n = 0, 0.0, 0
    for line in open(a.eval, encoding="utf-8"):
        if not line.strip():
            continue
        ex = json.loads(line)
        got = [p.source for p in rag.retriever.search(ex["question"], a.k)]
        n += 1
        if ex["source"] in got:
            hits += 1
            rr += 1.0 / (got.index(ex["source"]) + 1)
    print(json.dumps({"n": n, f"hit@{a.k}": hits / n if n else None, "mrr": rr / n if n else None}))


if __name__ == "__main__":
    main()
