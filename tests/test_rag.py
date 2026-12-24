"""Offline unit and integration tests for the PDF RAG pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.chunker import Chunk, chunk_documents, chunk_text
from rag.loader import PageDocument, load_pdf
from rag.qa import NOT_FOUND_MESSAGE, answer_question
from rag.store import VectorStore
from tests.conftest import FakeEmbedder, FakeLLM, create_sample_pdf


def test_loader_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_path = create_sample_pdf(
        tmp_path / "sample.pdf",
        [
            "Page one discusses vector search with FAISS.",
            "Page two covers chunk overlap and metadata.",
        ],
    )
    pages = load_pdf(pdf_path)

    assert len(pages) == 2
    assert pages[0].source == "sample.pdf"
    assert pages[0].page == 1
    assert "FAISS" in pages[0].text
    assert pages[1].page == 2
    assert "overlap" in pages[1].text


def test_chunker_respects_word_boundaries_overlap_and_pages() -> None:
    words = [f"word{i:03d}" for i in range(60)]
    text = " ".join(words)
    chunks = chunk_text(text, source="doc.pdf", page=3, chunk_size=120, overlap=30)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.source == "doc.pdf"
        assert chunk.page == 3
        assert len(chunk.text) <= 120
        # Every token in the chunk must be an intact word from the original list.
        for token in chunk.text.split():
            assert token in words

    # Consecutive chunks should share overlapping words.
    first_tokens = set(chunks[0].text.split())
    second_tokens = set(chunks[1].text.split())
    assert len(first_tokens & second_tokens) > 0


def test_chunk_documents_preserves_distinct_pages() -> None:
    docs = [
        PageDocument(text="Alpha beta gamma delta.", source="a.pdf", page=1),
        PageDocument(text="Epsilon zeta eta theta.", source="a.pdf", page=4),
    ]
    chunks = chunk_documents(docs, chunk_size=1000, overlap=150)
    assert [c.page for c in chunks] == [1, 4]
    assert [c.chunk_index for c in chunks] == [0, 1]


def test_chunker_rejects_invalid_params() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello world", source="a.pdf", page=1, chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello world", source="a.pdf", page=1, chunk_size=100, overlap=100)


def test_vector_store_retrieves_most_relevant_chunk() -> None:
    embedder = FakeEmbedder()
    chunks = [
        Chunk(text="Quarterly revenue grew by 15 percent in Europe.", source="fin.pdf", page=1, chunk_index=0),
        Chunk(text="FAISS IndexFlatIP performs exact inner product search.", source="tech.pdf", page=2, chunk_index=1),
        Chunk(text="Employee onboarding checklist and badge pickup.", source="hr.pdf", page=5, chunk_index=2),
    ]
    vectors = embedder.embed_texts([c.text for c in chunks])

    store = VectorStore()
    store.add(chunks, vectors)

    query_vec = embedder.embed_query("How does FAISS IndexFlatIP search work?")
    results = store.search(query_vec, top_k=2)

    assert len(results) == 2
    assert results[0].chunk.source == "tech.pdf"
    assert results[0].chunk.page == 2
    assert results[0].score >= results[1].score


def test_qa_prompt_contains_sources_and_preserves_order() -> None:
    embedder = FakeEmbedder()
    chunks = [
        Chunk(text="The refund window is 30 days from purchase.", source="policy.pdf", page=2, chunk_index=0),
        Chunk(text="Support hours are Monday to Friday.", source="policy.pdf", page=5, chunk_index=1),
    ]
    store = VectorStore()
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))

    llm = FakeLLM(known_keywords={"30 days": "The refund window is 30 days from purchase."})
    result = answer_question("What is the refund window?", embedder, store, llm, top_k=2)

    assert "30 days" in result.answer
    assert len(result.sources) == 2
    assert result.sources[0].chunk.page == 2
    assert result.sources[0].score >= result.sources[1].score
    assert "[Source 1: policy.pdf, page 2]" in llm.last_user_prompt
    assert "[Source 2: policy.pdf, page 5]" in llm.last_user_prompt


def test_qa_out_of_scope_question_returns_not_found() -> None:
    embedder = FakeEmbedder()
    chunks = [
        Chunk(text="The refund window is 30 days from purchase.", source="policy.pdf", page=2, chunk_index=0),
    ]
    store = VectorStore()
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))

    llm_unmatched = FakeLLM(known_keywords={"warranty": "Warranty is 1 year."})
    result = answer_question("What is the CEO's favorite food?", embedder, store, llm_unmatched, top_k=4)

    assert result.answer == NOT_FOUND_MESSAGE
    assert len(result.sources) == 1
