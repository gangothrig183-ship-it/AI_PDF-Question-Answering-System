"""Streamlit web app for the AI PDF Question Answering System."""

from __future__ import annotations

import os
from dotenv import load_dotenv
import streamlit as st

from ai_assistant import generate_answer, get_active_chat_provider
from embeddings import create_embeddings
from pdf_reader import PDFReadError, extract_pdf_data, format_extracted_text
from text_processor import process_pages
from vector_store import VectorStore

load_dotenv()

st.set_page_config(page_title="AI PDF Q&A", page_icon="📄", layout="wide")
st.title("📄 AI PDF Question Answering System")
st.caption("Upload one or more PDFs and ask questions grounded in your documents.")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()
if "extracted_docs" not in st.session_state:
    st.session_state.extracted_docs = {}

store: VectorStore = st.session_state.vector_store

with st.sidebar:
    st.header("Documents & Settings")
    provider_choice = st.selectbox(
        "AI Provider",
        options=["auto", "gemini", "openai", "extractive"],
        index=0,
        help="Auto uses GEMINI_API_KEY or OPENAI_API_KEY from .env, otherwise keyword mode.",
    )
    active_provider = get_active_chat_provider(provider_choice)
    st.info(f"Active mode: **{active_provider}**")

    chunk_size = st.slider("Chunk size (characters)", 400, 2000, 1000, 100)
    top_k = st.slider("Sources to retrieve", 2, 10, 5)

    uploaded_files = st.file_uploader(
        "Upload PDF file(s)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process PDFs", type="primary", disabled=not uploaded_files):
        with st.spinner("Reading and indexing PDFs..."):
            new_count = 0
            for uploaded in uploaded_files or []:
                file_key = f"{uploaded.name}:{uploaded.size}"
                if file_key in st.session_state.processed_files:
                    continue

                try:
                    pdf_data = extract_pdf_data(uploaded.getvalue())
                except PDFReadError as exc:
                    st.error(f"`{uploaded.name}`: {exc}")
                    continue

                if pdf_data["is_empty_or_scanned"]:
                    st.warning(f"`{uploaded.name}`: {pdf_data['message']}")
                    continue

                if pdf_data["message"]:
                    st.info(f"`{uploaded.name}`: {pdf_data['message']}")

                pages = list(pdf_data["pages"])
                st.session_state.extracted_docs[uploaded.name] = pdf_data

                chunks = process_pages(pages, uploaded.name, chunk_size=chunk_size)
                if not chunks:
                    st.warning(f"No readable text found in `{uploaded.name}`.")
                    continue

                vectors = None
                embed_model = ""
                try:
                    embedded = create_embeddings(
                        [str(c["text"]) for c in chunks],
                        provider=provider_choice,
                        task_type="RETRIEVAL_DOCUMENT",
                    )
                    if embedded is not None:
                        embed_model, vectors = embedded
                except Exception as exc:
                    st.warning(f"Embeddings failed for `{uploaded.name}` ({exc}); using keyword search.")

                store.add_chunks(chunks, vectors=vectors, embed_model=embed_model)
                st.session_state.processed_files.add(file_key)
                new_count += len(chunks)

            st.success(f"Indexed {new_count} new chunk(s). Total indexed: {len(store.items)}.")

    if st.button("Clear Library & Chat"):
        store.clear()
        st.session_state.messages = []
        st.session_state.processed_files = set()
        st.session_state.extracted_docs = {}
        st.rerun()

# Show extracted text with page numbers for processed PDFs
if st.session_state.extracted_docs:
    with st.expander("📖 View Extracted PDF Text (by page)", expanded=False):
        for doc_name, pdf_data in st.session_state.extracted_docs.items():
            st.subheader(f"{doc_name} ({pdf_data['total_pages']} page(s))")
            if pdf_data["message"]:
                st.info(str(pdf_data["message"]))
            formatted_text = format_extracted_text(list(pdf_data["pages"]))
            st.text_area(
                label=f"Extracted text from {doc_name}",
                value=formatted_text,
                height=260,
                key=f"preview_{doc_name}",
            )

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"View sources ({len(msg['sources'])})"):
                for idx, src in enumerate(msg["sources"], start=1):
                    st.markdown(f"**[{idx}] {src['source']} — Page {src['page']}**")
                    st.caption(str(src["text"])[:400])

# Handle new questions
question = st.chat_input("Ask a question about your uploaded PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not store.items:
            reply = "Please upload and click **Process PDFs** in the sidebar first."
            st.warning(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            with st.spinner("Searching PDFs and generating answer..."):
                q_vec = None
                q_model = ""
                try:
                    embedded_q = create_embeddings(
                        [question],
                        provider=provider_choice,
                        task_type="RETRIEVAL_QUERY",
                    )
                    if embedded_q is not None:
                        q_model, vecs = embedded_q
                        q_vec = vecs[0]
                except Exception:
                    pass

                sources = store.search(
                    question,
                    query_vector=q_vec,
                    embed_model=q_model,
                    top_k=top_k,
                )
                try:
                    answer, used_provider = generate_answer(
                        question,
                        sources,
                        provider=provider_choice,
                    )
                except Exception as exc:
                    answer = f"AI provider error: {exc}"
                    used_provider = "error"

            st.markdown(answer)
            st.caption(f"Mode: `{used_provider}` · Environment key loaded: `{'yes' if os.getenv('GEMINI_API_KEY') or os.getenv('OPENAI_API_KEY') else 'no'}`")
            if sources:
                with st.expander(f"View sources ({len(sources)})"):
                    for idx, src in enumerate(sources, start=1):
                        st.markdown(f"**[{idx}] {src['source']} — Page {src['page']}**")
                        st.caption(str(src["text"])[:400])

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
