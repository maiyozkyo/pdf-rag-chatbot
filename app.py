"""Streamlit UI for the PDF RAG Chatbot."""

from __future__ import annotations

import os

from dotenv import load_dotenv
import streamlit as st

from rag import (
    OpenAIEmbedder,
    OpenAILLM,
    VectorStore,
    answer_question,
    chunk_documents,
    load_pdf,
)

load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")
st.title("PDF RAG Chatbot")
st.caption("Upload one or more PDF files and ask questions grounded in their contents.")

api_key = os.getenv("OPENAI_API_KEY", "").strip()
model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

if not api_key:
    st.warning(
        "OPENAI_API_KEY is not set. Add it to a `.env` file (see `.env.example`) "
        "and restart the app to index PDFs and ask questions."
    )

if "store" not in st.session_state:
    st.session_state.store = VectorStore()
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    chunk_size = st.number_input("Chunk size (chars)", min_value=200, max_value=4000, value=1000, step=100)
    overlap = st.number_input("Overlap (chars)", min_value=0, max_value=1000, value=150, step=50)
    top_k = st.slider("Top-K sources", min_value=1, max_value=10, value=4)

    if st.button("Index PDFs", disabled=not uploaded_files or not api_key):
        if overlap >= chunk_size:
            st.error("Overlap must be smaller than chunk size.")
        else:
            with st.spinner("Extracting text, chunking, and embedding..."):
                all_pages = []
                for uploaded in uploaded_files:
                    uploaded.seek(0)
                    all_pages.extend(load_pdf(uploaded, source_name=uploaded.name))

                chunks = chunk_documents(
                    all_pages,
                    chunk_size=int(chunk_size),
                    overlap=int(overlap),
                )
                if not chunks:
                    st.warning("No extractable text was found in the uploaded PDFs.")
                else:
                    embedder = OpenAIEmbedder(api_key=api_key)
                    embeddings = embedder.embed_texts([c.text for c in chunks])
                    store = VectorStore()
                    store.add(chunks, embeddings)
                    st.session_state.store = store
                    st.session_state.indexed_files = [f.name for f in uploaded_files]
                    st.success(
                        f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s)."
                    )

    if st.session_state.indexed_files:
        st.subheader("Indexed files")
        for fname in st.session_state.indexed_files:
            st.write(f"- {fname}")

    st.divider()
    st.caption(f"Chat model: `{model_name}`")


def _render_sources(sources: list) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for i, res in enumerate(sources, start=1):
            chunk = res.chunk
            st.markdown(
                f"**{i}. {chunk.source} — Page {chunk.page}** (score: `{res.score:.3f}`)"
            )
            st.write(chunk.text)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant":
            _render_sources(msg.get("sources", []))

prompt = st.chat_input("Ask a question about your uploaded PDFs...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        if not api_key:
            reply = "Missing `OPENAI_API_KEY`. Please configure `.env` and restart the app."
            st.warning(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply, "sources": []})
        elif len(st.session_state.store) == 0:
            reply = "Please upload and index at least one PDF in the sidebar first."
            st.info(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply, "sources": []})
        else:
            with st.spinner("Searching and generating answer..."):
                embedder = OpenAIEmbedder(api_key=api_key)
                llm = OpenAILLM(api_key=api_key, model=model_name)
                result = answer_question(
                    question=prompt,
                    embedder=embedder,
                    store=st.session_state.store,
                    llm=llm,
                    top_k=top_k,
                )
            st.write(result.answer)
            _render_sources(result.sources)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "sources": result.sources,
                }
            )
