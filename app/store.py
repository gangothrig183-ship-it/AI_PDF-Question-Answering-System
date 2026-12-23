from __future__ import annotations

import array
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.models import ChatMessageRecord, ChunkRecord, Citation, DocumentRecord


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pack_vector(values: list[float] | None) -> bytes | None:
    if not values:
        return None
    return array.array("f", values).tobytes()


def _unpack_vector(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    arr = array.array("f")
    arr.frombytes(blob)
    return arr.tolist()


class KnowledgeStore:
    """SQLite-backed store for uploaded PDFs, chunks, embeddings, and chat history."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.uploads_dir = data_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = data_dir / "library.db"
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB,
                    embed_model TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    provider TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    retrieval_mode TEXT NOT NULL DEFAULT '',
                    document_ids_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                """
            )

    def add_document(
        self,
        *,
        doc_id: str,
        filename: str,
        stored_filename: str,
        file_size: int,
        page_count: int,
        char_count: int,
        chunks: list[tuple[int, int, str]],
        embeddings: list[list[float]] | None = None,
        embed_model: str = "",
    ) -> DocumentRecord:
        uploaded_at = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, stored_filename, file_size,
                    page_count, chunk_count, char_count, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    stored_filename,
                    file_size,
                    page_count,
                    len(chunks),
                    char_count,
                    uploaded_at,
                ),
            )
            rows = []
            for idx, (page_num, chunk_idx, text) in enumerate(chunks):
                vec = embeddings[idx] if embeddings and idx < len(embeddings) else None
                rows.append(
                    (
                        str(uuid4()),
                        doc_id,
                        page_num,
                        chunk_idx,
                        text,
                        _pack_vector(vec),
                        embed_model if vec else "",
                    )
                )
            conn.executemany(
                """
                INSERT INTO chunks (
                    id, document_id, page_number, chunk_index, text, embedding, embed_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        return DocumentRecord(
            id=doc_id,
            filename=filename,
            stored_filename=stored_filename,
            file_size=file_size,
            page_count=page_count,
            chunk_count=len(chunks),
            embedded_count=len(embeddings) if embeddings else 0,
            embed_model=embed_model if embeddings else "",
            char_count=char_count,
            uploaded_at=uploaded_at,
        )

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    d.*,
                    COALESCE(SUM(CASE WHEN c.embedding IS NOT NULL THEN 1 ELSE 0 END), 0) AS embedded_count,
                    COALESCE(MAX(CASE WHEN c.embed_model != '' THEN c.embed_model ELSE NULL END), '') AS embed_model
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.uploaded_at DESC
                """
            ).fetchall()
        return [
            DocumentRecord(
                id=row["id"],
                filename=row["filename"],
                stored_filename=row["stored_filename"],
                file_size=row["file_size"],
                page_count=row["page_count"],
                chunk_count=row["chunk_count"],
                embedded_count=row["embedded_count"],
                embed_model=row["embed_model"],
                char_count=row["char_count"],
                uploaded_at=row["uploaded_at"],
            )
            for row in rows
        ]

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    d.*,
                    COALESCE(SUM(CASE WHEN c.embedding IS NOT NULL THEN 1 ELSE 0 END), 0) AS embedded_count,
                    COALESCE(MAX(CASE WHEN c.embed_model != '' THEN c.embed_model ELSE NULL END), '') AS embed_model
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.id = ?
                GROUP BY d.id
                """,
                (doc_id,),
            ).fetchone()
        if row is None:
            return None
        return DocumentRecord(
            id=row["id"],
            filename=row["filename"],
            stored_filename=row["stored_filename"],
            file_size=row["file_size"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            embedded_count=row["embedded_count"],
            embed_model=row["embed_model"],
            char_count=row["char_count"],
            uploaded_at=row["uploaded_at"],
        )

    def delete_document(self, doc_id: str) -> bool:
        doc = self.get_document(doc_id)
        if doc is None:
            return False
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        pdf_path = self.uploads_dir / doc.stored_filename
        if pdf_path.exists():
            pdf_path.unlink(missing_ok=True)
        return True

    def get_chunks(self, document_ids: list[str] | None = None) -> list[ChunkRecord]:
        with self._connect() as conn:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                rows = conn.execute(
                    f"""
                    SELECT c.id, c.document_id, d.filename, c.page_number,
                           c.chunk_index, c.text, c.embedding, c.embed_model
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.document_id IN ({placeholders})
                    ORDER BY d.uploaded_at DESC, c.chunk_index ASC
                    """,
                    document_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.id, c.document_id, d.filename, c.page_number,
                           c.chunk_index, c.text, c.embedding, c.embed_model
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    ORDER BY d.uploaded_at DESC, c.chunk_index ASC
                    """
                ).fetchall()

        return [
            ChunkRecord(
                id=row["id"],
                document_id=row["document_id"],
                filename=row["filename"],
                page_number=row["page_number"],
                chunk_index=row["chunk_index"],
                text=row["text"],
                embedding=_unpack_vector(row["embedding"]),
                embed_model=row["embed_model"],
            )
            for row in rows
        ]

    def update_chunk_embeddings(
        self,
        chunk_ids: list[str],
        embeddings: list[list[float]],
        embed_model: str,
    ) -> None:
        with self._connect() as conn:
            conn.executemany(
                "UPDATE chunks SET embedding = ?, embed_model = ? WHERE id = ?",
                [
                    (_pack_vector(vec), embed_model, cid)
                    for cid, vec in zip(chunk_ids, embeddings, strict=True)
                ],
            )

    def add_message(
        self,
        *,
        role: str,
        content: str,
        citations: list[Citation] | None = None,
        provider: str = "",
        model: str = "",
        retrieval_mode: str = "",
        document_ids: list[str] | None = None,
    ) -> ChatMessageRecord:
        msg = ChatMessageRecord(
            id=str(uuid4()),
            role=role,  # type: ignore[arg-type]
            content=content,
            citations=citations or [],
            provider=provider,
            model=model,
            retrieval_mode=retrieval_mode,
            document_ids=document_ids or [],
            created_at=_utc_now(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, role, content, citations_json, provider, model,
                    retrieval_mode, document_ids_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.id,
                    msg.role,
                    msg.content,
                    json.dumps([c.model_dump() for c in msg.citations]),
                    msg.provider,
                    msg.model,
                    msg.retrieval_mode,
                    json.dumps(msg.document_ids),
                    msg.created_at,
                ),
            )
        return msg

    def list_messages(self, limit: int = 100) -> list[ChatMessageRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages ORDER BY created_at DESC LIMIT ?
                ) sub
                ORDER BY created_at ASC
                """,
                (limit,),
            ).fetchall()

        results: list[ChatMessageRecord] = []
        for row in rows:
            raw_citations = json.loads(row["citations_json"] or "[]")
            raw_doc_ids = json.loads(row["document_ids_json"] or "[]")
            results.append(
                ChatMessageRecord(
                    id=row["id"],
                    role=row["role"],
                    content=row["content"],
                    citations=[Citation.model_validate(c) for c in raw_citations],
                    provider=row["provider"],
                    model=row["model"],
                    retrieval_mode=row["retrieval_mode"],
                    document_ids=raw_doc_ids,
                    created_at=row["created_at"],
                )
            )
        return results

    def clear_messages(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages")

    def stats(self) -> tuple[int, int]:
        with self._connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return int(doc_count), int(chunk_count)
