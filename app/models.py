from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    id: str
    filename: str
    stored_filename: str
    file_size: int
    page_count: int
    chunk_count: int
    embedded_count: int = 0
    embed_model: str = ""
    char_count: int
    uploaded_at: str


class ChunkRecord(BaseModel):
    id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    embedding: list[float] | None = None
    embed_model: str = ""


class Citation(BaseModel):
    index: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    score: float
    snippet: str


class ChatMessageRecord(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] = Field(default_factory=list)
    provider: str = ""
    model: str = ""
    retrieval_mode: str = ""
    document_ids: list[str] = Field(default_factory=list)
    created_at: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    document_ids: list[str] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    user_message: ChatMessageRecord
    assistant_message: ChatMessageRecord
    warning: str | None = None


class UploadResponse(BaseModel):
    document: DocumentRecord
    embedded: bool
    warning: str | None = None


class ReindexResponse(BaseModel):
    documents_processed: int
    chunks_embedded: int
    embed_model: str
    warning: str | None = None


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    active_provider: str
    active_model: str
