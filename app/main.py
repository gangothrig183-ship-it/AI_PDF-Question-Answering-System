"""FastAPI backend unifying PyMuPDF, chunking, Gemini embeddings, FAISS, and SQLite."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_assistant import (
    AI_KNOWLEDGE_LABEL,
    AssistantError,
    generate_answer,
    get_active_chat_provider,
    normalize_answer_mode,
)
from app.config import (
    BASE_DIR,
    SettingsUpdateRequest,
    apply_settings_update,
    load_settings,
    to_public_view,
)
from chat_history import ChatHistoryStore
from document_store import PersistentDocumentStore, sanitize_pdf_filename
from embeddings import create_embeddings, get_embedding_provider
from pdf_reader import PDFReadError, extract_pdf_data, format_extracted_text
from text_processor import process_pages
from vector_store import VectorStore

load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

DEFAULT_PROD_ORIGINS = [
    "https://ai-pdf-question-answering-system.vercel.app",
]

LOCAL_DEV_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def _allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return [*DEFAULT_PROD_ORIGINS, *LOCAL_DEV_ORIGINS]
    parsed: list[str] = []
    for origin in raw.split(","):
        cleaned = origin.strip().rstrip("/")
        if cleaned and cleaned not in parsed:
            parsed.append(cleaned)
    return parsed or [*DEFAULT_PROD_ORIGINS, *LOCAL_DEV_ORIGINS]


def _allowed_origin_regex() -> str | None:
    raw = os.getenv("ALLOWED_ORIGIN_REGEX", "").strip()
    return raw or None


def _has_api_key() -> bool:
    return bool(
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )


def _public_doc(doc: dict[str, Any], include_text: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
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
        "uploaded_at": doc.get("uploaded_at", ""),
    }
    if include_text:
        payload["extracted_text"] = doc.get("extracted_text", "")
    return payload


class SessionCreatePayload(BaseModel):
    title: str = ""


class AskPayload(BaseModel):
    question: str = Field(default="")
    provider: str = Field(default="auto")
    mode: str = Field(default="pdf_only")
    top_k: int = Field(default=5, ge=1, le=15)
    doc_ids: list[str] = Field(default_factory=list)
    session_id: str | None = None


class BackendState:
    def __init__(self, data_dir: Path | str | None = None, chat_db_path: Path | str | None = None) -> None:
        self.lock = Lock()
        self.settings = load_settings()
        self.doc_store = PersistentDocumentStore(data_dir=data_dir)
        self.history_store = ChatHistoryStore(
            db_path=Path(chat_db_path) if chat_db_path else None
        )
        self.vector_store = VectorStore()
        self.active_session_id: str | None = None

        # Restore persisted PDF chunks, vectors, and FAISS index on startup.
        self.doc_store.load_into_vector_store(self.vector_store)

        # Restore the most recent saved study session so refreshes/restarts keep context.
        recent_sessions = self.history_store.list_sessions(include_empty=False)
        if recent_sessions:
            self.active_session_id = str(recent_sessions[0]["id"])


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.ctx = BackendState()
    yield


app = FastAPI(
    title="AI PDF Question Answering System API",
    description="Production-ready FastAPI backend using PyMuPDF, Gemini Embeddings, FAISS, and SQLite.",
    version="2.0.0",
    lifespan=lifespan,
)

_cors_origins = _allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_allowed_origin_regex(),
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = BASE_DIR / "static"


def _ctx(request: Request) -> BackendState:
    if not hasattr(request.app.state, "ctx"):
        request.app.state.ctx = BackendState()
    return request.app.state.ctx


@app.get("/", include_in_schema=False)
async def root() -> JSONResponse:
    return JSONResponse(
        {
            "service": "AI PDF Question Answering System API",
            "status": "ok",
            "docs": "/docs",
            "health": "/api/health",
        }
    )


@app.get("/studio", include_in_schema=False)
async def serve_legacy_studio() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health(request: Request, provider: str = Query(default="auto")) -> JSONResponse:
    ctx = _ctx(request)
    with ctx.lock:
        doc_count = len(ctx.doc_store.list_documents(include_text=False))
        chunk_count = len(ctx.vector_store.items)
        faiss_enabled = ctx.vector_store.using_faiss
        embed_model = ctx.vector_store.embed_model
        session_count = len(ctx.history_store.list_sessions(include_empty=False))
    return JSONResponse(
        {
            "status": "ok",
            "active_provider": get_active_chat_provider(provider),
            "embedding_provider": get_embedding_provider(provider),
            "has_api_key": _has_api_key(),
            "document_count": doc_count,
            "chunk_count": chunk_count,
            "session_count": session_count,
            "faiss_enabled": faiss_enabled,
            "embed_model": embed_model,
            "backend": "fastapi",
        }
    )


@app.get("/api/settings")
async def get_settings(request: Request):
    ctx = _ctx(request)
    return to_public_view(ctx.settings)


@app.put("/api/settings")
async def update_settings(payload: SettingsUpdateRequest, request: Request):
    ctx = _ctx(request)
    with ctx.lock:
        ctx.settings = apply_settings_update(ctx.settings, payload)
        return to_public_view(ctx.settings)


@app.get("/api/documents")
async def list_documents(request: Request) -> JSONResponse:
    ctx = _ctx(request)
    with ctx.lock:
        docs = [_public_doc(d) for d in ctx.doc_store.list_documents(include_text=False)]
    return JSONResponse({"documents": docs})


@app.get("/api/documents/{doc_id}")
async def get_document(doc_id: str, request: Request) -> JSONResponse:
    ctx = _ctx(request)
    with ctx.lock:
        doc = ctx.doc_store.get_document(doc_id, include_text=True)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return JSONResponse({"document": _public_doc(doc, include_text=True)})


@app.get("/api/documents/{doc_id}/file")
async def get_document_file(doc_id: str, request: Request) -> FileResponse:
    ctx = _ctx(request)
    with ctx.lock:
        doc = ctx.doc_store.get_document(doc_id, include_text=False)
        pdf_path = ctx.doc_store.get_pdf_path(doc_id)
    if doc is None or pdf_path is None:
        raise HTTPException(status_code=404, detail="PDF file not found.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc["name"]}"'},
    )


@app.post("/api/upload")
async def upload_pdfs(
    request: Request,
    files: list[UploadFile] = File(default=[]),
    file: list[UploadFile] = File(default=[]),
    provider: str = Form(default="auto"),
    chunk_size: int = Form(default=1000),
    chunk_overlap: int = Form(default=150),
) -> JSONResponse:
    ctx = _ctx(request)
    uploaded = [*files, *file]
    if not uploaded:
        raise HTTPException(status_code=400, detail="No PDF file received. Please select a .pdf file.")

    safe_chunk_size = max(300, min(4000, chunk_size))
    safe_overlap = max(0, min(safe_chunk_size // 2, chunk_overlap))
    selected_provider = provider.strip() or "auto"

    added: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    warnings: list[str] = []

    for item in uploaded:
        filename = sanitize_pdf_filename(item.filename)
        file_bytes = await item.read()

        if len(file_bytes) > MAX_UPLOAD_BYTES:
            errors.append(
                {
                    "name": filename,
                    "error": f"File exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
                }
            )
            continue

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
            chunk_size=safe_chunk_size,
            chunk_overlap=safe_overlap,
        )
        if not chunks:
            errors.append({"name": filename, "error": "No readable text could be extracted."})
            continue

        doc_id = str(uuid4())
        for chunk in chunks:
            chunk["doc_id"] = doc_id

        vectors: list[list[float]] | None = None
        embed_model = ""
        warning_msg = str(pdf_data["message"] or "")

        try:
            embedded = create_embeddings(
                [str(c["text"]) for c in chunks],
                provider=selected_provider,
                task_type="RETRIEVAL_DOCUMENT",
            )
            if embedded is not None:
                embed_model, vectors = embedded
        except Exception as exc:
            embed_warn = f"Embeddings unavailable ({exc}); using keyword search."
            warning_msg = f"{warning_msg} {embed_warn}".strip()

        if warning_msg:
            warnings.append(f"{filename}: {warning_msg}")

        doc_record: dict[str, Any] = {
            "id": doc_id,
            "name": filename,
            "size": len(file_bytes),
            "total_pages": int(pdf_data["total_pages"]),
            "pages_with_text": len(pages),
            "empty_pages": list(pdf_data["empty_pages"]),
            "chunk_count": len(chunks),
            "embedded": vectors is not None,
            "embed_model": embed_model,
            "warning": warning_msg,
            "extracted_text": format_extracted_text(pages),
        }

        with ctx.lock:
            saved_doc = ctx.doc_store.save_document(
                doc_record=doc_record,
                pdf_bytes=file_bytes,
                chunks=chunks,
                vectors=vectors,
                embed_model=embed_model,
            )
            ctx.vector_store.add_chunks(chunks, vectors=vectors, embed_model=embed_model)
            ctx.doc_store.save_faiss_index(ctx.vector_store)

        added.append(_public_doc(saved_doc))

    if not added and errors:
        return JSONResponse(
            status_code=400,
            content={"error": errors[0]["error"], "errors": errors, "documents": []},
        )

    return JSONResponse({"documents": added, "warnings": warnings, "errors": errors})


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str, request: Request) -> JSONResponse:
    ctx = _ctx(request)
    with ctx.lock:
        deleted = ctx.doc_store.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        ctx.vector_store.remove_document(doc_id)
        ctx.doc_store.save_faiss_index(ctx.vector_store)
    return JSONResponse({"deleted": True, "id": doc_id})


@app.get("/api/sessions")
async def list_sessions(request: Request) -> JSONResponse:
    ctx = _ctx(request)
    with ctx.lock:
        sessions = ctx.history_store.list_sessions(include_empty=False)
        current_id = ctx.active_session_id
    return JSONResponse({"sessions": sessions, "active_session_id": current_id})


@app.post("/api/sessions")
async def create_session(request: Request, payload: SessionCreatePayload | None = None) -> JSONResponse:
    ctx = _ctx(request)
    title = (payload.title.strip() if payload and payload.title else "") or "New Study Chat"
    with ctx.lock:
        session = ctx.history_store.create_session(title=title)
        ctx.active_session_id = str(session["id"])
    return JSONResponse({"session": session, "messages": []}, status_code=201)


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, request: Request) -> JSONResponse:
    ctx = _ctx(request)
    with ctx.lock:
        session = ctx.history_store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")
        loaded_messages = ctx.history_store.get_messages(session_id)
        ctx.active_session_id = session_id
    return JSONResponse({"session": session, "messages": loaded_messages})


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, request: Request) -> JSONResponse:
    ctx = _ctx(request)
    with ctx.lock:
        deleted = ctx.history_store.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Chat session not found.")
        if ctx.active_session_id == session_id:
            ctx.active_session_id = None
        current_id = ctx.active_session_id
    return JSONResponse({"deleted": True, "id": session_id, "active_session_id": current_id})


@app.get("/api/messages")
async def get_messages(request: Request, session_id: str = Query(default="")) -> JSONResponse:
    ctx = _ctx(request)
    requested_sid = session_id.strip()
    with ctx.lock:
        if requested_sid:
            loaded = ctx.history_store.get_messages(requested_sid)
            return JSONResponse({"messages": loaded, "session_id": requested_sid})
        if ctx.active_session_id:
            loaded = ctx.history_store.get_messages(ctx.active_session_id)
            return JSONResponse({"messages": loaded, "session_id": ctx.active_session_id})
        return JSONResponse({"messages": [], "session_id": None})


@app.post("/api/clear")
async def clear_all(request: Request) -> JSONResponse:
    ctx = _ctx(request)
    with ctx.lock:
        ctx.doc_store.clear_all()
        ctx.vector_store.clear()
        if ctx.active_session_id:
            ctx.history_store.clear_session_messages(ctx.active_session_id)
    return JSONResponse({"cleared": True})


@app.post("/api/ask")
async def ask_question(payload: AskPayload, request: Request) -> JSONResponse:
    ctx = _ctx(request)
    question = payload.question.strip()
    provider = payload.provider.strip() or "auto"

    try:
        answer_mode = normalize_answer_mode(payload.mode)
    except AssistantError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    requested_doc_ids = [str(d).strip() for d in payload.doc_ids if str(d).strip()]

    with ctx.lock:
        all_docs = ctx.doc_store.list_documents(include_text=False)
        has_chunks = bool(ctx.vector_store.items)
        if requested_doc_ids:
            req_set = set(requested_doc_ids)
            active_docs = [
                {"id": str(d["id"]), "name": str(d["name"])}
                for d in all_docs
                if str(d["id"]) in req_set
            ]
            active_doc_ids = [d["id"] for d in active_docs]
        else:
            active_docs = [{"id": str(d["id"]), "name": str(d["name"])} for d in all_docs]
            active_doc_ids = []

    if requested_doc_ids and not active_docs:
        raise HTTPException(
            status_code=400,
            detail="The selected PDF is no longer available. Please select another PDF.",
        )

    if answer_mode == "pdf_only" and not has_chunks:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF before asking a question.",
        )

    warning: str | None = None
    q_vec: list[float] | None = None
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

        with ctx.lock:
            raw_sources = ctx.vector_store.search(
                question,
                query_vector=q_vec,
                embed_model=q_model,
                top_k=payload.top_k,
                doc_ids=active_doc_ids or None,
            )
            if answer_mode == "ai_knowledge" and not raw_sources and ctx.vector_store.items:
                allowed = set(active_doc_ids) if active_doc_ids else None
                scoped_items = [
                    item
                    for item in ctx.vector_store.items
                    if allowed is None or str(item.get("doc_id", "")) in allowed
                ]
                raw_sources = [
                    {k: v for k, v in item.items() if k != "vector"} | {"score": 0.0}
                    for item in scoped_items[: payload.top_k]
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
    retrieval_label = "none" if not has_chunks else ("semantic" if q_vec is not None else "keyword")

    target_doc_names = [d["name"] for d in active_docs]
    source_doc_names: list[str] = []
    for src in sources:
        name = src["source"]
        if name not in source_doc_names:
            source_doc_names.append(name)

    user_msg: dict[str, Any] = {
        "id": str(uuid4()),
        "role": "user",
        "content": question,
        "mode": answer_mode,
        "target_docs": target_doc_names,
    }
    assistant_msg: dict[str, Any] = {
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

    with ctx.lock:
        session = ctx.history_store.ensure_session(
            (payload.session_id or "").strip() or ctx.active_session_id
        )
        ctx.active_session_id = str(session["id"])
        user_msg = ctx.history_store.add_message(ctx.active_session_id, user_msg)
        assistant_msg = ctx.history_store.add_message(ctx.active_session_id, assistant_msg)
        updated_session = ctx.history_store.get_session(ctx.active_session_id)

    return JSONResponse(
        {
            "answer": answer,
            "provider": used_provider,
            "mode": answer_mode,
            "disclaimer": disclaimer,
            "sources": sources,
            "target_docs": target_doc_names,
            "retrieval": retrieval_label,
            "warning": warning,
            "session_id": ctx.active_session_id,
            "session": updated_session,
            "user_message": user_msg,
            "assistant_message": assistant_msg,
        }
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
