# AtliqAI HR Policy Assistant (RAG)

A simple Retrieval-Augmented Generation app for querying AtliqAI's HR policy
document (`hr_policies.txt`) through a Streamlit UI.

- **Embeddings**: local `sentence-transformers` (`all-MiniLM-L6-v2`) — no API key needed for embedding.
- **Vector store**: [Qdrant](https://qdrant.tech/), run in embedded/local mode (no Docker/server needed) — data persisted to `qdrant_data/`.
- **Answer generation**: OpenAI (`gpt-4o-mini`) — needs an `OPENAI_API_KEY`.
- **UI**: Streamlit.
- **Project management**: [uv](https://docs.astral.sh/uv/).

Ingestion (chunking + embedding + writing to Qdrant) is a separate, one-time
step from querying, so you don't re-embed the document on every question.

## Project layout

- `hr_policies.txt` — source HR policy document.
- `config.py` — shared paths/settings (chunk size, model names, collection name, etc).
- `ingest.py` — one-time ingestion: chunks the policy doc by section headings, embeds each chunk, and stores it in a local Qdrant collection.
- `retrieve.py` — retrieval + answer generation: embeds a question, searches the existing Qdrant index, and calls OpenAI to produce a grounded answer.
- `app.py` — Streamlit UI that wires `retrieve.py` up to a text box.

## Setup

```bash
uv sync
cp .env.example .env
# then edit .env and set OPENAI_API_KEY=sk-...
```

## Usage

1. Build the vector index (run once, or again whenever `hr_policies.txt` changes):

   ```bash
   uv run ingest.py
   ```

2. Launch the UI:

   ```bash
   uv run streamlit run app.py
   ```

3. Open the app in your browser (Streamlit prints the local URL, typically
   http://localhost:8501) and ask a question, e.g. "How many sick leaves am
   I entitled to?".

If `OPENAI_API_KEY` isn't set, the app falls back to showing the raw
retrieved policy excerpts instead of a generated answer.
