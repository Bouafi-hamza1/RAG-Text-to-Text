# Text-to-Text RAG Pipeline

A compact, testable Retrieval-Augmented Generation (RAG) pipeline: documents are chunked, indexed, retrieved for a question, and an LLM answers using only the retrieved passages, with source attribution.

## Problem statement
LLMs answer from their training data, which may be outdated or unrelated to private documents, and they can hallucinate. Answers must be grounded in a given knowledge base and traceable to their sources.

## Objectives
- Ingest `.txt` / `.md` documents and split them into overlapping chunks.
- Retrieve the most relevant passages for a question.
- Generate an answer constrained to the retrieved context, with citations.
- Degrade gracefully (extractive answer) when no LLM key is configured.
- Provide a retrieval evaluation script (hit@k, MRR) for your own question set.

## Technologies used
Python 3.10+, scikit-learn (TF-IDF), NumPy, Anthropic API (optional), pytest

## System architecture
```
documents ──► chunking (sliding window) ──► TF-IDF index
                                                │
question ──► retriever (cosine similarity, top-k) ──► prompt builder ──► LLM / extractive fallback ──► answer + sources
```
`rag/chunking.py`, `rag/retriever.py`, `rag/generator.py`, `rag/pipeline.py`, `cli.py`, `evaluate.py`.

## Implementation methodology
Chunks of 120 words with 30 words of overlap by default (configurable). Retrieval is sparse and deterministic, so results are reproducible without a GPU or an embedding model. The generator prompt instructs the model to answer only from context and to say it does not know otherwise.

## Algorithms explained
- **Sliding-window chunking** keeps boundary sentences in at least one chunk.
- **TF-IDF (1-2 grams, sublinear TF) + cosine similarity** for retrieval.
- **Grounded prompting**: context + question, with an explicit refusal rule.
- **Evaluation**: hit@k and mean reciprocal rank (MRR).

## Installation guide
```bash
git clone https://github.com/Bouafi-hamza1/rag-text-to-text.git
cd rag-text-to-text
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Secrets are read from environment variables only (see `.env.example`); no key is stored in the code.

## How to run
```bash
python cli.py --docs data/sample_docs "How does RAG reduce hallucinations?"
# with an LLM: export ANTHROPIC_API_KEY=... first
python evaluate.py --docs data/sample_docs --eval my_eval.jsonl   # {"question": "...", "source": "file.txt"}
```

Run the tests with `python -m pytest -q`.

## Results and evaluation
5 unit tests (chunking, retrieval ranking, no-match behaviour, input validation) pass.

## Future improvements
Dense embeddings and hybrid (BM25 + vector) search; re-ranking; PDF ingestion; answer-faithfulness evaluation; streaming responses.
