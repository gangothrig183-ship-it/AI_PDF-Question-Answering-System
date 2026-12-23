from __future__ import annotations

import re
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    BASE_DIR,
    AppSettings,
    PublicSettingsView,
    SettingsUpdateRequest,
    apply_settings_update,
    load_settings,
    to_public_view,
)
from app.models import (
    AskRequest,
    AskResponse,
    ChatMessageRecord,
    DocumentRecord,
    HealthResponse,
    ReindexResponse,
    UploadResponse,
)
from app.pdf_utils import chunk_pages, extract_pdf_pages
from app.providers import ProviderError, active_chat_label, active_embed_label, embed_texts
from app.rag import answer_question
from app.store import KnowledgeStore

SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "document.pdf").name
    cleaned = SAFE_NAME_RE.sub("_", base).strip("._") or "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:180]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    store = KnowledgeStore(settings.resolve_data_dir())
    app.state.settings = settings
    app.state.store = store
    yield


app = FastAPI(
    title="AI PDF Q&A Studio",
    description="Local-first multi-PDF Retrieval-Augmented Generation workspace.",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR = BASE_DIR / "static"


def _get_state(request: Request) -> tuple[AppSettings, KnowledgeStore]:
    return request.app.state.settings, request.app.state.store


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings, store = _get_state(request)
    docs, chunks = store.stats()
    provider, model = active_chat_label(settings)
    return HealthResponse(
        status="ok",
        documents=docs,
        chunks=chunks,
        active_provider=provider,
        active_model=model,
    )


@app.get("/api/settings", response_model=PublicSettingsView)
async def get_settings(request: Request) -> PublicSettingsView:
    settings, _ = _get_state(request)
    return to_public_view(settings)


@app.put("/api/settings", response_model=PublicSettingsView)
async def update_settings(payload: SettingsUpdateRequest, request: Request) -> PublicSettingsView:
    settings, _ = _get_state(request)
    updated = apply_settings_update(settings, payload)
    request.app.state.settings = updated
    return to_public_view(updated)


@app.get("/api/documents", response_model=list[DocumentRecord])
async def list_documents(request: Request) -> list[DocumentRecord]:
    _, store = _get_state(request)
    return store.list_documents()


@app.post("/api/documents/upload", response_model=UploadResponse)
async def upload_document(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    settings, store = _get_state(request)

    filename = _sanitize_filename(file.filename)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    pdf_bytes = await file.read()

    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(pdf_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    try:
        page_count, pages = extract_pdf_pages(pdf_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    text_chunks = chunk_pages(
        pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not text_chunks:
        raise HTTPException(
            status_code=422,
            detail=(
                "No extractable text was found in this PDF. "
                "It appears to be image-only/scanned and would require OCR."
            ),
        )

    doc_id = str(uuid4())
    stored_filename = f"{doc_id}.pdf"
    pdf_path = store.uploads_dir / stored_filename
    pdf_path.write_bytes(pdf_bytes)

    warning: str | None = None
    embeddings: list[list[float]] | None = None
    embed_tag = ""

    if active_embed_label(settings) is not None:
        try:
            result = await embed_texts(
                settings,
                [chunk.text for chunk in text_chunks],
                task_type="RETRIEVAL_DOCUMENT",
            )
            if result is not None:
                embed_tag, embeddings = result
        except ProviderError as exc:
            warning = (
                f"PDF indexed with keyword search only because embeddings failed ({exc}). "
                "You can re-index later from Settings."
            )

    char_count = sum(len(page.text) for page in pages)
    doc = store.add_document(
        doc_id=doc_id,
        filename=filename,
        stored_filename=stored_filename,
        file_size=len(pdf_bytes),
        page_count=page_count,
        char_count=char_count,
        chunks=[(c.page_number, c.chunk_index, c.text) for c in text_chunks],
        embeddings=embeddings,
        embed_model=embed_tag,
    )

    return UploadResponse(document=doc, embedded=embeddings is not None, warning=warning)


@app.get("/api/documents/{doc_id}/file")
async def get_document_file(doc_id: str, request: Request) -> FileResponse:
    _, store = _get_state(request)
    doc = store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    pdf_path = store.uploads_dir / doc.stored_filename
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF file is missing on disk.")

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc.filename}"'},
    )


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str, request: Request) -> JSONResponse:
    _, store = _get_state(request)
    deleted = store.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return JSONResponse({"deleted": True, "id": doc_id})


@app.post("/api/documents/reindex", response_model=ReindexResponse)
async def reindex_embeddings(request: Request) -> ReindexResponse:
    settings, store = _get_state(request)
    embed_info = active_embed_label(settings)
    if embed_info is None:
        raise HTTPException(
            status_code=400,
            detail="Configure Gemini, OpenAI, or Ollama in Settings before generating embeddings.",
        )

    chunks = store.get_chunks()
    if not chunks:
        return ReindexResponse(
            documents_processed=0,
            chunks_embedded=0,
            embed_model=embed_info[1],
            warning="No documents uploaded yet.",
        )

    try:
        result = await embed_texts(
            settings,
            [chunk.text for chunk in chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if result is None:
        raise HTTPException(status_code=400, detail="Embeddings are not available for this provider.")

    embed_tag, vectors = result
    store.update_chunk_embeddings([chunk.id for chunk in chunks], vectors, embed_tag)
    doc_ids = {chunk.document_id for chunk in chunks}
    return ReindexResponse(
        documents_processed=len(doc_ids),
        chunks_embedded=len(vectors),
        embed_model=embed_tag,
    )


@app.get("/api/messages", response_model=list[ChatMessageRecord])
async def get_messages(request: Request) -> list[ChatMessageRecord]:
    _, store = _get_state(request)
    return store.list_messages(limit=100)


@app.delete("/api/messages")
async def clear_messages(request: Request) -> JSONResponse:
    _, store = _get_state(request)
    store.clear_messages()
    return JSONResponse({"cleared": True})


@app.post("/api/chat", response_model=AskResponse)
async def ask(payload: AskRequest, request: Request) -> AskResponse:
    settings, store = _get_state(request)
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    selected_docs = [doc_id for doc_id in payload.document_ids if doc_id]
    chunks = store.get_chunks(selected_docs or None)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No indexed PDF content found. Upload a PDF or adjust the document filter.",
        )

    history = store.list_messages(limit=20)
    top_k = payload.top_k or settings.top_k

    answer, citations, provider, model, retrieval_mode, warning = await answer_question(
        settings=settings,
        question=question,
        chunks=chunks,
        history=history,
        top_k=top_k,
    )

    user_msg = store.add_message(
        role="user",
        content=question,
        document_ids=selected_docs,
    )
    assistant_msg = store.add_message(
        role="assistant",
        content=answer,
        citations=citations,
        provider=provider,
        model=model,
        retrieval_mode=retrieval_mode,
        document_ids=selected_docs,
    )

    return AskResponse(
        user_message=user_msg,
        assistant_message=assistant_msg,
        warning=warning,
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
