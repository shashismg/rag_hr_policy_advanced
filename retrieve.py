"""Retrieval + answer generation over the already-ingested Qdrant collection.

Does NOT re-embed the document; assumes ingest.py has already been run.
"""

import os

from openai import OpenAI
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config import COLLECTION_NAME, EMBEDDING_MODEL, OPENAI_MODEL, QDRANT_PATH, TOP_K

_embedder: SentenceTransformer | None = None
_client: QdrantClient | None = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_qdrant_client() -> QdrantClient:
    global _client
    if _client is None:
        if not QDRANT_PATH.exists():
            raise FileNotFoundError(
                f"No Qdrant data found at {QDRANT_PATH}. Run `uv run ingest.py` first."
            )
        _client = QdrantClient(path=str(QDRANT_PATH))
    return _client


def retrieve_chunks(question: str, top_k: int = TOP_K) -> list[dict]:
    embedder = get_embedder()
    client = get_qdrant_client()

    query_vector = embedder.encode(question).tolist()
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
    ).points

    return [
        {"heading": r.payload["heading"], "text": r.payload["text"], "score": r.score}
        for r in results
    ]


def generate_answer(question: str, chunks: list[dict]) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return (
            "OPENAI_API_KEY not set — showing retrieved policy excerpts only.\n\n"
            + "\n\n".join(f"[{c['heading']}]\n{c['text']}" for c in chunks)
        )

    context = "\n\n".join(f"[{c['heading']}]\n{c['text']}" for c in chunks)
    prompt = (
        "You are an HR policy assistant for AtliqAI. Answer the question using ONLY "
        "the policy excerpts below. If the excerpts don't contain the answer, say so "
        "clearly instead of guessing.\n\n"
        f"Policy excerpts:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


def answer_question(question: str, top_k: int = TOP_K) -> dict:
    chunks = retrieve_chunks(question, top_k=top_k)
    answer = generate_answer(question, chunks)
    return {"answer": answer, "chunks": chunks}
