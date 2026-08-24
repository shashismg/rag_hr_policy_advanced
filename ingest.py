"""One-time ingestion: chunk hr_policies.txt, embed, and store in Qdrant.

Run with: uv run ingest.py
"""

import shutil

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from config import (
    COLLECTION_NAME,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    HR_POLICY_FILE,
    QDRANT_PATH,
)


def chunk_document(text: str) -> list[dict]:
    """Split the policy doc into chunks along its ### subsections.

    Each chunk keeps its section heading (## ...) and subsection heading
    (### ...) prefixed, so embeddings and the LLM context retain the topic.
    """
    lines = text.splitlines()
    chunks = []
    section = ""
    subsection = ""
    buffer: list[str] = []

    def flush():
        content = "\n".join(buffer).strip()
        if content:
            heading = " / ".join(h for h in (section, subsection) if h)
            chunks.append({"heading": heading, "text": content})

    for line in lines:
        if line.startswith("## "):
            flush()
            buffer = []
            section = line.lstrip("# ").strip()
            subsection = ""
        elif line.startswith("### "):
            flush()
            buffer = []
            subsection = line.lstrip("# ").strip()
        elif line.strip() == "---" or line.startswith("# "):
            continue
        else:
            buffer.append(line)
    flush()

    return chunks


def main():
    text = HR_POLICY_FILE.read_text(encoding="utf-8")
    chunks = chunk_document(text)
    print(f"Created {len(chunks)} chunks from {HR_POLICY_FILE.name}")

    print(f"Loading embedding model '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts_to_embed = [f"{c['heading']}\n{c['text']}" for c in chunks]
    embeddings = model.encode(texts_to_embed, show_progress_bar=True)

    if QDRANT_PATH.exists():
        shutil.rmtree(QDRANT_PATH)

    client = QdrantClient(path=str(QDRANT_PATH))
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={"heading": chunks[i]["heading"], "text": chunks[i]["text"]},
        )
        for i in range(len(chunks))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    client.close()

    print(f"Ingested {len(points)} chunks into Qdrant collection '{COLLECTION_NAME}' at {QDRANT_PATH}")


if __name__ == "__main__":
    main()
