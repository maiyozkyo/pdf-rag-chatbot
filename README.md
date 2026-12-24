# PDF RAG Chatbot

A lightweight Retrieval-Augmented Generation (RAG) chatbot for asking questions over uploaded PDF documents, built with Python, OpenAI, FAISS, and Streamlit.

## What It Does

- Upload one or more PDF files in the Streamlit sidebar.
- Extract text page by page while preserving source filenames and 1-indexed page numbers.
- Split text into word-boundary-aware overlapping chunks and index them in an in-memory FAISS vector store.
- Answer user questions grounded strictly in the top-k retrieved excerpts, displaying expandable **Sources** (filename, page number, similarity score, and excerpt) under each response.
- Handle missing `OPENAI_API_KEY` gracefully with a clear UI warning instead of crashing.

## How It Works

```text
PDF Upload(s)
   |
   v
rag.loader (pypdf, page-level text + page numbers)
   |
   v
rag.chunker (1000-char chunks, 150-char overlap, word-safe)
   |
   v
rag.embedder (OpenAI text-embedding-3-small)
   |
   v
rag.store (FAISS IndexFlatIP with L2-normalized vectors)
   |
   v
User Question --> Embed Query --> Top-4 Chunks --> OpenAI Chat (gpt-4o-mini) --> Answer + Sources
```

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables:

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set `OPENAI_API_KEY`. Optionally override `OPENAI_MODEL` (defaults to `gpt-4o-mini`).

4. Run the Streamlit app:

   ```bash
   streamlit run app.py
   ```

## Run Tests

The test suite runs completely offline using deterministic `FakeEmbedder` and `FakeLLM` test doubles and a temporary PDF generated during the test run:

```bash
pytest -q
```

## Design Notes

- **FAISS (`IndexFlatIP` + L2 normalization):** Normalizing embeddings before adding them to `IndexFlatIP` computes exact cosine similarity without requiring a separate vector database service.
- **Chunk size (1000 chars) and overlap (150 chars):** 1000-character chunks keep enough surrounding context for coherent retrieval while keeping prompts compact; 150-character overlap preserves continuity across chunk boundaries without splitting mid-word.
- **Layered `rag/` package:** Separating `loader`, `chunker`, `embedder`, `store`, and `qa` behind clean interfaces (`Embedder`, `LLMClient`) allows offline unit and integration testing without network calls.

## Limitations

- **Prototype:** Designed for local single-user exploration.
- **No authentication:** The Streamlit app has no user login or access control.
- **Local & in-memory:** Uploaded PDFs and the FAISS index live in Streamlit session state and are cleared when the session restarts.
- **Text-based PDFs only:** Scanned image-only PDFs without embedded text require OCR before indexing.
