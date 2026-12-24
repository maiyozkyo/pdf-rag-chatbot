"""Lightweight RAG package for PDF question answering."""

from rag.chunker import Chunk, chunk_documents, chunk_text
from rag.embedder import Embedder, OpenAIEmbedder
from rag.loader import PageDocument, load_pdf
from rag.qa import LLMClient, OpenAILLM, QAResult, answer_question, build_prompt
from rag.store import SearchResult, VectorStore

__all__ = [
    "Chunk",
    "Embedder",
    "LLMClient",
    "OpenAIEmbedder",
    "OpenAILLM",
    "PageDocument",
    "QAResult",
    "SearchResult",
    "VectorStore",
    "answer_question",
    "build_prompt",
    "chunk_documents",
    "chunk_text",
    "load_pdf",
]
