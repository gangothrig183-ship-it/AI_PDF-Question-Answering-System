"""SQLite + disk persistence for uploaded PDFs, chunks, embeddings, and FAISS index."""

from __future__ import annotations

import array
import json
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from vector_store import VectorStore

try:
    import faiss  # type: ignore[import-not-found]
except ImportError:
    faiss = None  # type: ignore[assignment]

BASE_DIR = Path(__file__).resolve().parent
SAFE_FILE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_data_dir(data_dir: Path | str | None = None) -> Path:
    if data_dir is not None:
        path = Path(data_dir)
    else:
        configured = os.getenv("DATA_DIR", "data").strip() or "data"
        path = Path(configured)
    if not path.is_absolute():
        path = BASE_DIR / path
    path.mkdir(parents=True, exist_ok=True)
    (path / "uploads").mkdir(parents=True, exist_ok=True)
    return path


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


def sanitize_pdf_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "document.pdf").name
    cleaned = SAFE_FILE_RE.sub("_", base).strip("._") or "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:180]


class PersistentDocumentStore:
    """Persist uploaded PDF files, extracted text, chunks, embeddings, and FAISS index."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = _resolve_data_dir(data_dir)
        self.uploads_dir = self.data_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "documents.db"
        self.faiss_index_path = self.data_dir / "faiss.index"
        self.faiss_meta_path = self.data_dir / "faiss_meta.json"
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
                CREATE TABLE IF NOT EXISTS pdf_documents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    total_pages INTEGER NOT NULL,
                    pages_with_text INTEGER NOT NULL,
                    empty_pages_json TEXT NOT NULL DEFAULT '[]',
                    chunk_count INTEGER NOT NULL,
                    embedded INTEGER NOT NULL DEFAULT 0,
                    embed_model TEXT NOT NULL DEFAULT '',
                    warning TEXT NOT NULL DEFAULT '',
                    extracted_text TEXT NOT NULL DEFAULT '',
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pdf_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    vector BLOB,
                    embed_model TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (doc_id) REFERENCES pdf_documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_pdf_chunks_doc ON pdf_chunks(doc_id);
                """
            )

    def save_document(
        self,
        *,
        doc_record: dict[str, Any],
        pdf_bytes: bytes,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]] | None = None,
        embed_model: str = "",
    ) -> dict[str, Any]:
        doc_id = str(doc_record["id"])
        stored_filename = f"{doc_id}.pdf"
        (self.uploads_dir / stored_filename).write_bytes(pdf_bytes)

        uploaded_at = str(doc_record.get("uploaded_at") or _utc_now())
        saved = dict(doc_record)
        saved["stored_filename"] = stored_filename
        saved["uploaded_at"] = uploaded_at

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pdf_documents (
                    id, name, stored_filename, size, total_pages, pages_with_text,
                    empty_pages_json, chunk_count, embedded, embed_model, warning,
                    extracted_text, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    str(saved["name"]),
                    stored_filename,
                    int(saved["size"]),
                    int(saved["total_pages"]),
                    int(saved["pages_with_text"]),
                    json.dumps(list(saved.get("empty_pages") or [])),
                    len(chunks),
                    1 if vectors else 0,
                    embed_model if vectors else "",
                    str(saved.get("warning") or ""),
                    str(saved.get("extracted_text") or ""),
                    uploaded_at,
                ),
            )
            chunk_rows = []
            for idx, chunk in enumerate(chunks):
                vec = vectors[idx] if vectors and idx < len(vectors) else None
                chunk_rows.append(
                    (
                        doc_id,
                        int(chunk.get("chunk_index", idx)),
                        str(chunk.get("source", saved["name"])),
                        int(chunk.get("page", 1)),
                        str(chunk.get("text", "")),
                        _pack_vector(vec),
                        embed_model if vec else "",
                    )
                )
            conn.executemany(
                """
                INSERT INTO pdf_chunks (
                    doc_id, chunk_index, source, page, text, vector, embed_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )

        return saved

    def _row_to_doc(self, row: sqlite3.Row, include_text: bool = False) -> dict[str, Any]:
        try:
            empty_pages = json.loads(row["empty_pages_json"] or "[]")
        except Exception:
            empty_pages = []
        payload: dict[str, Any] = {
            "id": row["id"],
            "name": row["name"],
            "stored_filename": row["stored_filename"],
            "size": int(row["size"]),
            "total_pages": int(row["total_pages"]),
            "pages_with_text": int(row["pages_with_text"]),
            "empty_pages": empty_pages,
            "chunk_count": int(row["chunk_count"]),
            "embedded": bool(row["embedded"]),
            "embed_model": row["embed_model"],
            "warning": row["warning"],
            "uploaded_at": row["uploaded_at"],
        }
        if include_text:
            payload["extracted_text"] = row["extracted_text"]
        return payload

    def list_documents(self, include_text: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pdf_documents ORDER BY uploaded_at DESC, rowid DESC"
            ).fetchall()
        return [self._row_to_doc(row, include_text=include_text) for row in rows]

    def get_document(self, doc_id: str, include_text: bool = True) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pdf_documents WHERE id = ?",
                (doc_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_doc(row, include_text=include_text)

    def get_pdf_path(self, doc_id: str) -> Path | None:
        doc = self.get_document(doc_id, include_text=False)
        if doc is None:
            return None
        path = self.uploads_dir / str(doc["stored_filename"])
        return path if path.exists() else None

    def delete_document(self, doc_id: str) -> bool:
        doc = self.get_document(doc_id, include_text=False)
        if doc is None:
            return False
        with self._connect() as conn:
            conn.execute("DELETE FROM pdf_documents WHERE id = ?", (doc_id,))
        pdf_path = self.uploads_dir / str(doc["stored_filename"])
        if pdf_path.exists():
            pdf_path.unlink(missing_ok=True)
        return True

    def clear_all(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT stored_filename FROM pdf_documents").fetchall()
            conn.execute("DELETE FROM pdf_documents")
        for row in rows:
            path = self.uploads_dir / str(row["stored_filename"])
            if path.exists():
                path.unlink(missing_ok=True)
        self.faiss_index_path.unlink(missing_ok=True)
        self.faiss_meta_path.unlink(missing_ok=True)

    def load_into_vector_store(self, vector_store: VectorStore) -> tuple[int, int]:
        """Reload all persisted chunks and vectors into `vector_store` on startup."""
        vector_store.clear()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, chunk_index, source, page, text, vector, embed_model
                FROM pdf_chunks
                ORDER BY id ASC
                """
            ).fetchall()

        if not rows:
            return 0, 0

        loaded_embedded = 0
        for row in rows:
            vec = _unpack_vector(row["vector"])
            embed_model = str(row["embed_model"] or "")
            item: dict[str, object] = {
                "doc_id": str(row["doc_id"]),
                "chunk_index": int(row["chunk_index"]),
                "source": str(row["source"]),
                "page": int(row["page"]),
                "text": str(row["text"]),
                "vector": vec if (vec and embed_model) else None,
                "embed_model": embed_model if (vec and embed_model) else "",
            }
            if item["vector"] is not None:
                loaded_embedded += 1
                vector_store.embed_model = embed_model
            vector_store.items.append(item)

        # Warm the FAISS index from disk if valid, otherwise rebuild safely from SQLite vectors.
        self._try_load_or_save_faiss_index(vector_store)
        return len(rows), loaded_embedded

    def save_faiss_index(self, vector_store: VectorStore) -> bool:
        """Persist the active model's FAISS IndexFlatIP to disk alongside metadata."""
        if faiss is None:
            return False

        model = vector_store.embed_model
        if not model:
            self.faiss_index_path.unlink(missing_ok=True)
            self.faiss_meta_path.unlink(missing_ok=True)
            return False

        rows: list[np.ndarray] = []
        dimension: int | None = None
        for item in vector_store.items:
            if item.get("embed_model") != model:
                continue
            vec = item.get("vector")
            if not isinstance(vec, list) or not vec:
                continue
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm == 0.0 or not np.all(np.isfinite(arr)):
                continue
            if dimension is None:
                dimension = int(arr.size)
            elif int(arr.size) != dimension:
                continue
            rows.append(arr / norm)

        if not rows or dimension is None:
            self.faiss_index_path.unlink(missing_ok=True)
            self.faiss_meta_path.unlink(missing_ok=True)
            return False

        matrix = np.vstack(rows).astype(np.float32)
        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)
        faiss.write_index(index, str(self.faiss_index_path))
        self.faiss_meta_path.write_text(
            json.dumps(
                {
                    "embed_model": model,
                    "dimension": dimension,
                    "vector_count": len(rows),
                    "saved_at": _utc_now(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return True

    def _try_load_or_save_faiss_index(self, vector_store: VectorStore) -> None:
        if faiss is None or not vector_store.embed_model:
            return
        if self.faiss_index_path.exists() and self.faiss_meta_path.exists():
            try:
                meta = json.loads(self.faiss_meta_path.read_text(encoding="utf-8"))
                expected_count = sum(
                    1
                    for item in vector_store.items
                    if item.get("embed_model") == vector_store.embed_model
                    and isinstance(item.get("vector"), list)
                )
                if (
                    meta.get("embed_model") == vector_store.embed_model
                    and int(meta.get("vector_count", -1)) == expected_count
                ):
                    faiss.read_index(str(self.faiss_index_path))
                    return
            except Exception:
                # Corrupted or stale index file -> rebuild cleanly from SQLite vectors.
                pass
        self.save_faiss_index(vector_store)
