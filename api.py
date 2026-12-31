"""Flask REST API wrapping the existing Python PDF Q&A modules."""

from __future__ import annotations

import os
from threading import Lock
from uuid import uuid4

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS

# Reuse the existing Python AI modules without modifying or duplicating them.
from ai_assistant import (
    AI_KNOWLEDGE_LABEL,
    AssistantError,
    generate_answer,
    get_active_chat_provider,
    normalize_answer_mode,
)
from chat_history import ChatHistoryStore
from embeddings import create_embeddings, get_embedding_provider
from pdf_reader import PDFReadError, extract_pdf_data, format_extracted_text
from text_processor import process_pages
from vector_store import VectorStore

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload size

_default_flask_origins = [
    "https://ai-pdf-question-answering-system.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
_env_origins = [
    o.strip().rstrip("/")
    for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]
CORS(
    app,
    resources={
        r"/api/*": {
            "origins": _env_origins or _default_flask_origins
        }
    },
)

# Shared in-memory state protected by a lock for thread safety.
_lock = Lock()
store = VectorStore()
history_store = ChatHistoryStore()
documents: list[dict[str, object]] = []
messages: list[dict[str, object]] = []
active_session_id: str | None = None


def _get_or_create_active_session_id() -> str:
    global active_session_id
    session = history_store.ensure_session(active_session_id)
    active_session_id = str(session["id"])
    return active_session_id


def _has_api_key() -> bool:
    return bool(
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )


def _public_doc(doc: dict[str, object], include_text: bool = False) -> dict[str, object]:
    payload = {
        "id": doc["id"],
        "name": doc["name"],
        "size": doc["size"],
        "total_pages": doc["total_pages"],
        "pages_with_text": doc["pages_with_text"],
        "empty_pages": doc["empty_pages"],
        "chunk_count": doc["chunk_count"],
        "embedded": doc["embedded"],
        "embed_model": doc["embed_model"],
        "warning": doc["warning"],
    }
    if include_text:
        payload["extracted_text"] = doc["extracted_text"]
    return payload


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"error": "File is too large. Maximum upload size is 50 MB."}), 413


@app.get("/api/health")
def health():
    provider = request.args.get("provider", "auto")
    with _lock:
        doc_count = len(documents)
        chunk_count = len(store.items)
    return jsonify(
        {
            "status": "ok",
            "active_provider": get_active_chat_provider(provider),
            "embedding_provider": get_embedding_provider(provider),
            "has_api_key": _has_api_key(),
            "document_count": doc_count,
            "chunk_count": chunk_count,
        }
    )


@app.get("/api/documents")
def list_documents():
    with _lock:
        return jsonify({"documents": [_public_doc(d) for d in documents]})


@app.get("/api/documents/<doc_id>")
def get_document(doc_id: str):
    with _lock:
        for doc in documents:
            if doc["id"] == doc_id:
                return jsonify({"document": _public_doc(doc, include_text=True)})
    return jsonify({"error": "Document not found."}), 404


@app.post("/api/upload")
def upload_pdfs():
    uploaded_files = request.files.getlist("files") or request.files.getlist("file")
    if not uploaded_files:
        return jsonify({"error": "No PDF file received. Please select a .pdf file."}), 400

    provider = request.form.get("provider", "auto").strip() or "auto"
    try:
        chunk_size = max(300, min(4000, int(request.form.get("chunk_size", "1000"))))
    except ValueError:
        chunk_size = 1000
    try:
        chunk_overlap = max(0, min(chunk_size // 2, int(request.form.get("chunk_overlap", "150"))))
    except ValueError:
        chunk_overlap = 150

    added: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    warnings: list[str] = []

    for f in uploaded_files:
        filename = (f.filename or "document.pdf").strip()
        file_bytes = f.read()

        try:
            pdf_data = extract_pdf_data(file_bytes)
        except PDFReadError as exc:
            errors.append({"name": filename, "error": str(exc)})
            continue

        if pdf_data["is_empty_or_scanned"]:
            errors.append({"name": filename, "error": str(pdf_data["message"])})
            continue

        pages = list(pdf_data["pages"])
        chunks = process_pages(
            pages,
            source_name=filename,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            errors.append({"name": filename, "error": "No readable text could be extracted."})
            continue

        doc_id = str(uuid4())
        for chunk in chunks:
            chunk["doc_id"] = doc_id

        vectors = None
        embed_model = ""
        warning_msg = str(pdf_data["message"] or "")

        try:
            embedded = create_embeddings(
                [str(c["text"]) for c in chunks],
                provider=provider,
                task_type="RETRIEVAL_DOCUMENT",
            )
            if embedded is not None:
                embed_model, vectors = embedded
        except Exception as exc:
            embed_warn = f"Embeddings unavailable ({exc}); using keyword search."
            warning_msg = f"{warning_msg} {embed_warn}".strip()

        if warning_msg:
            warnings.append(f"{filename}: {warning_msg}")

        doc_record = {
            "id": doc_id,
            "name": filename,
            "size": len(file_bytes),
            "total_pages": pdf_data["total_pages"],
            "pages_with_text": len(pages),
            "empty_pages": pdf_data["empty_pages"],
            "chunk_count": len(chunks),
            "embedded": vectors is not None,
            "embed_model": embed_model,
            "warning": warning_msg,
            "extracted_text": format_extracted_text(pages),
        }

        with _lock:
            store.add_chunks(chunks, vectors=vectors, embed_model=embed_model)
            documents.insert(0, doc_record)

        added.append(_public_doc(doc_record))

    if not added and errors:
        return jsonify({"error": errors[0]["error"], "errors": errors, "documents": []}), 400

    return jsonify(
        {
            "documents": added,
            "warnings": warnings,
            "errors": errors,
        }
    )


@app.delete("/api/documents/<doc_id>")
def delete_document(doc_id: str):
    with _lock:
        original_len = len(documents)
        documents[:] = [d for d in documents if d["id"] != doc_id]
        if len(documents) == original_len:
            return jsonify({"error": "Document not found."}), 404
        store.items[:] = [item for item in store.items if item.get("doc_id") != doc_id]
    return jsonify({"deleted": True, "id": doc_id})


@app.get("/api/sessions")
def list_sessions():
    with _lock:
        sessions = history_store.list_sessions(include_empty=False)
        current_id = active_session_id
    return jsonify({"sessions": sessions, "active_session_id": current_id})


@app.post("/api/sessions")
def create_session():
    global active_session_id
    body = request.get_json(silent=True) or {}
    title = str(body.get("title", "")).strip() or "New Study Chat"
    with _lock:
        session = history_store.create_session(title=title)
        active_session_id = str(session["id"])
        messages.clear()
    return jsonify({"session": session, "messages": []}), 201


@app.get("/api/sessions/<session_id>")
def get_session(session_id: str):
    global active_session_id
    with _lock:
        session = history_store.get_session(session_id)
        if session is None:
            return jsonify({"error": "Chat session not found."}), 404
        loaded_messages = history_store.get_messages(session_id)
        active_session_id = session_id
        messages[:] = loaded_messages
    return jsonify({"session": session, "messages": loaded_messages})


@app.delete("/api/sessions/<session_id>")
def delete_session(session_id: str):
    global active_session_id
    with _lock:
        deleted = history_store.delete_session(session_id)
        if not deleted:
            return jsonify({"error": "Chat session not found."}), 404
        if active_session_id == session_id:
            active_session_id = None
            messages.clear()
        current_id = active_session_id
    return jsonify({"deleted": True, "id": session_id, "active_session_id": current_id})


@app.get("/api/messages")
def get_messages():
    requested_session_id = request.args.get("session_id", "").strip()
    with _lock:
        if requested_session_id:
            loaded = history_store.get_messages(requested_session_id)
            return jsonify({"messages": loaded, "session_id": requested_session_id})
        if active_session_id:
            loaded = history_store.get_messages(active_session_id)
            messages[:] = loaded
            return jsonify({"messages": loaded, "session_id": active_session_id})
        return jsonify({"messages": list(messages), "session_id": None})


@app.post("/api/clear")
def clear_all():
    with _lock:
        store.clear()
        documents.clear()
        if active_session_id:
            history_store.clear_session_messages(active_session_id)
        messages.clear()
    return jsonify({"cleared": True})


@app.post("/api/ask")
def ask_question():
    body = request.get_json(silent=True) or {}
    question = str(body.get("question", "")).strip()
    provider = str(body.get("provider", "auto")).strip() or "auto"
    raw_mode = body.get("mode", "pdf_only")
    try:
        answer_mode = normalize_answer_mode(raw_mode)
    except AssistantError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        top_k = max(1, min(15, int(body.get("top_k", 5))))
    except (TypeError, ValueError):
        top_k = 5

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    raw_doc_ids = body.get("doc_ids")
    requested_doc_ids: list[str] = []
    if isinstance(raw_doc_ids, list):
        requested_doc_ids = [str(d).strip() for d in raw_doc_ids if str(d).strip()]

    with _lock:
        has_chunks = bool(store.items)
        if requested_doc_ids:
            req_set = set(requested_doc_ids)
            active_docs = [
                {"id": str(d["id"]), "name": str(d["name"])}
                for d in documents
                if str(d["id"]) in req_set
            ]
            active_doc_ids = [d["id"] for d in active_docs]
        else:
            active_docs = [{"id": str(d["id"]), "name": str(d["name"])} for d in documents]
            active_doc_ids = []

    if requested_doc_ids and not active_docs:
        return jsonify({"error": "The selected PDF is no longer available. Please select another PDF."}), 400

    if answer_mode == "pdf_only" and not has_chunks:
        return jsonify({"error": "Please upload at least one PDF before asking a question."}), 400

    warning = None
    q_vec = None
    q_model = ""
    raw_sources: list[dict[str, object]] = []

    if has_chunks:
        try:
            embedded_q = create_embeddings(
                [question],
                provider=provider,
                task_type="RETRIEVAL_QUERY",
            )
            if embedded_q is not None:
                q_model, vecs = embedded_q
                q_vec = vecs[0]
        except Exception as exc:
            warning = f"Semantic search unavailable ({exc}); used keyword search."

        with _lock:
            raw_sources = store.search(
                question,
                query_vector=q_vec,
                embed_model=q_model,
                top_k=top_k,
                doc_ids=active_doc_ids or None,
            )
            # In AI Knowledge mode, if keyword search found nothing (e.g. "solve all MCQs"),
            # share the first stored chunks (scoped to active PDFs) so the AI can read the questions.
            if answer_mode == "ai_knowledge" and not raw_sources and store.items:
                allowed = set(active_doc_ids) if active_doc_ids else None
                scoped_items = [
                    item
                    for item in store.items
                    if allowed is None or str(item.get("doc_id", "")) in allowed
                ]
                raw_sources = [
                    {k: v for k, v in item.items() if k != "vector"} | {"score": 0.0}
                    for item in scoped_items[:top_k]
                ]

    sources = [
        {
            "index": idx,
            "source": str(src.get("source", "PDF")),
            "page": int(src.get("page", 1)),
            "score": float(src.get("score", 0.0)),
            "text": str(src.get("text", "")),
        }
        for idx, src in enumerate(raw_sources, start=1)
    ]

    try:
        answer, used_provider = generate_answer(
            question,
            raw_sources,
            provider=provider,
            mode=answer_mode,
        )
    except Exception as exc:
        error_warn = f"AI model error ({exc}); showing matching PDF passages instead."
        warning = f"{warning} {error_warn}".strip() if warning else error_warn
        answer, used_provider = generate_answer(
            question,
            raw_sources,
            provider="extractive",
            fallback_reason=str(exc),
            mode=answer_mode,
        )

    if used_provider == "no-context":
        sources = []

    disclaimer = (
        AI_KNOWLEDGE_LABEL
        if answer_mode == "ai_knowledge" and used_provider not in ("extractive-keyword", "no-context")
        else None
    )
    retrieval_label = (
        "none" if not has_chunks else ("semantic" if q_vec is not None else "keyword")
    )

    # Build clear human-readable list of which PDF(s) answered this question
    target_doc_names = [d["name"] for d in active_docs]
    source_doc_names: list[str] = []
    for src in sources:
        name = src["source"]
        if name not in source_doc_names:
            source_doc_names.append(name)

    user_msg = {
        "id": str(uuid4()),
        "role": "user",
        "content": question,
        "mode": answer_mode,
        "target_docs": target_doc_names,
    }
    assistant_msg = {
        "id": str(uuid4()),
        "role": "assistant",
        "content": answer,
        "provider": used_provider,
        "mode": answer_mode,
        "disclaimer": disclaimer,
        "sources": sources,
        "target_docs": source_doc_names or target_doc_names,
        "retrieval": retrieval_label,
    }

    requested_session_id = str(body.get("session_id", "")).strip() or None
    with _lock:
        global active_session_id
        session = history_store.ensure_session(requested_session_id or active_session_id)
        active_session_id = str(session["id"])
        user_msg = history_store.add_message(active_session_id, user_msg)
        assistant_msg = history_store.add_message(active_session_id, assistant_msg)
        messages.extend([user_msg, assistant_msg])
        updated_session = history_store.get_session(active_session_id)

    return jsonify(
        {
            "answer": answer,
            "provider": used_provider,
            "mode": answer_mode,
            "disclaimer": disclaimer,
            "sources": sources,
            "target_docs": target_doc_names,
            "retrieval": retrieval_label,
            "warning": warning,
            "session_id": active_session_id,
            "session": updated_session,
            "user_message": user_msg,
            "assistant_message": assistant_msg,
        }
    )


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5001"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=port, debug=debug)
