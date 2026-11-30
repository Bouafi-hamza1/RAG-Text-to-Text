"""Usage: python cli.py --docs data/sample_docs "What is retrieval-augmented generation?" """
import argparse
import json

from rag import RAGPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Text-to-text RAG")
    ap.add_argument("question")
    ap.add_argument("--docs", default="data/sample_docs")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    rag = RAGPipeline(k=a.k)
    n = rag.ingest_dir(a.docs)
    print(f"Indexed {n} chunks")
    print(json.dumps(rag.ask(a.question), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
