"""Store PDF chunk embeddings and run FAISS similarity search with keyword fallback."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

import numpy as np

from embeddings import (
    EmbeddingError,
    are_embeddings_compatible,
    embed_documents,
    embed_query,
)

try:
    import faiss  # type: ignore[import-not-found]
except ImportError:
    faiss = None  # type: ignore[assignment]

DEFAULT_TOP_K = 5
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
        "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "this", "to", "was", "were", "what", "when", "where", "which", "who",
        "why", "with",
    }
)


def _tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in tokens if len(tok) > 1 and tok not in STOPWORDS]
    return filtered if filtered else [tok for tok in tokens if len(tok) > 1]


def _normalize_vector(vector: Sequence[float]) -> np.ndarray | None:
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return None
    return arr / norm


def _is_faiss_available() -> bool:
    return faiss is not None


class VectorStore:
    """In-memory vector store powered by FAISS cosine similarity search.

    Integrates directly with `embeddings.py` for generating document and query
    vectors, preserves all PDF metadata (including page numbers), and falls back
    to BM25 keyword search when no embeddings are available.
    """

    def __init__(self) -> None:
        self.items: list[dict[str, object]] = []
        self.embed_model: str = ""
        # Cache FAISS indexes per (embedding model, optional doc_ids filter) along with a snapshot
        # signature so external mutations (e.g. api.py editing `store.items[:]`) rebuild safely.
        self._index_cache: dict[
            tuple[str, frozenset[str] | None],
            tuple[object, list[int], int, tuple[tuple[int, int], ...]],
        ] = {}

    @property
    def using_faiss(self) -> bool:
        """Return True when the native FAISS library is available."""
        return _is_faiss_available()

    def clear(self) -> None:
        """Remove all stored chunks, embeddings, and cached FAISS indexes."""
        self.items.clear()
        self.embed_model = ""
        self._index_cache.clear()

    def remove_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to `doc_id` and invalidate cached indexes."""
        before = len(self.items)
        self.items[:] = [item for item in self.items if item.get("doc_id") != doc_id]
        self._index_cache.clear()
        return before - len(self.items)

    def add_chunks(
        self,
        chunks: list[dict[str, object]],
        vectors: list[list[float]] | None = None,
        embed_model: str = "",
    ) -> None:
        """Add processed PDF chunk records (and optional embedding vectors)."""
        if not chunks:
            return

        if vectors is not None and len(vectors) != len(chunks):
            raise ValueError(
                f"Number of vectors ({len(vectors)}) must match number of chunks ({len(chunks)})."
            )

        if vectors and embed_model:
            self.embed_model = embed_model

        for idx, chunk in enumerate(chunks):
            record = dict(chunk)
            raw_vec = vectors[idx] if vectors is not None else None
            if raw_vec is not None and embed_model:
                if _normalize_vector(raw_vec) is None:
                    raise ValueError(f"Embedding vector at index {idx} is empty, zero, or non-finite.")
                record["vector"] = [float(v) for v in raw_vec]
                record["embed_model"] = embed_model
            else:
                record["vector"] = None
                record["embed_model"] = ""
            self.items.append(record)

        self._index_cache.clear()

    def index_chunks(
        self,
        chunks: list[dict[str, object]],
        provider: str = "auto",
        use_cache: bool = True,
    ) -> tuple[int, str]:
        """Embed `chunks` via `embeddings.py` and store them in the vector store.

        Returns (number_of_chunks_added, embed_model_label_or_empty).
        """
        if not chunks:
            return 0, ""

        texts = [str(chunk.get("text", "")) for chunk in chunks]
        embedded = embed_documents(texts, provider=provider, use_cache=use_cache)
        if embedded is None:
            self.add_chunks(chunks, vectors=None, embed_model="")
            return len(chunks), ""

        model_label, vectors = embedded
        self.add_chunks(chunks, vectors=vectors, embed_model=model_label)
        return len(chunks), model_label

    def _build_faiss_index(
        self,
        embed_model: str,
        dimension: int,
        doc_id_filter: frozenset[str] | None = None,
    ) -> tuple[object | None, list[int]]:
        """Build or reuse a FAISS IndexFlatIP (cosine similarity) for `embed_model`."""
        matching_positions: list[int] = []
        matrix_rows: list[np.ndarray] = []
        signature_parts: list[tuple[int, int]] = []

        for pos, item in enumerate(self.items):
            if doc_id_filter is not None and str(item.get("doc_id", "")) not in doc_id_filter:
                continue
            if item.get("embed_model") != embed_model:
                continue
            vec = item.get("vector")
            if not isinstance(vec, list) or len(vec) != dimension:
                continue
            normalized = _normalize_vector(vec)
            if normalized is None:
                continue
            matching_positions.append(pos)
            matrix_rows.append(normalized)
            signature_parts.append((id(item), len(vec)))

        if not matching_positions:
            return None, []

        signature = tuple(signature_parts)
        cache_key = (embed_model, doc_id_filter)
        cached = self._index_cache.get(cache_key)
        if cached is not None:
            cached_index, cached_positions, cached_dim, cached_sig = cached
            if cached_dim == dimension and cached_sig == signature:
                return cached_index, cached_positions

        matrix = np.vstack(matrix_rows).astype(np.float32)

        if _is_faiss_available():
            index = faiss.IndexFlatIP(dimension)
            index.add(matrix)
            self._index_cache[cache_key] = (index, matching_positions, dimension, signature)
            return index, matching_positions

        # Fallback if FAISS is unavailable in the environment.
        self._index_cache[cache_key] = (matrix, matching_positions, dimension, signature)
        return matrix, matching_positions

    def _vector_search(
        self,
        query_vector: list[float],
        embed_model: str,
        top_k: int,
        doc_id_filter: frozenset[str] | None = None,
    ) -> list[dict[str, object]]:
        q_norm = _normalize_vector(query_vector)
        if q_norm is None or not embed_model:
            return []

        dimension = int(q_norm.size)
        index_obj, positions = self._build_faiss_index(embed_model, dimension, doc_id_filter)
        if index_obj is None or not positions:
            return []

        limit = min(top_k, len(positions))
        if _is_faiss_available():
            scores_arr, ids_arr = index_obj.search(q_norm.reshape(1, -1), limit)  # type: ignore[union-attr]
            raw_pairs = zip(scores_arr[0].tolist(), ids_arr[0].tolist())
        else:
            # Matrix dot product fallback equals cosine similarity since rows are L2-normalized.
            sims = index_obj @ q_norm  # type: ignore[operator]
            best_order = np.argsort(sims)[::-1][:limit]
            raw_pairs = ((float(sims[i]), int(i)) for i in best_order)

        results: list[dict[str, object]] = []
        for score, local_idx in raw_pairs:
            if local_idx < 0 or local_idx >= len(positions):
                continue
            item = self.items[positions[local_idx]]
            item_vec = item.get("vector")
            if not isinstance(item_vec, list):
                continue
            if not are_embeddings_compatible(
                str(item.get("embed_model", "")),
                embed_model,
                item_vec,
                query_vector,
            ):
                continue
            record = {k: v for k, v in item.items() if k != "vector"}
            record["score"] = round(float(score), 4)
            results.append(record)

        return results

    def _keyword_search(
        self,
        query: str,
        top_k: int,
        doc_id_filter: frozenset[str] | None = None,
    ) -> list[dict[str, object]]:
        """Rank chunks using BM25 when semantic vectors are unavailable."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        candidates = [
            item
            for item in self.items
            if doc_id_filter is None or str(item.get("doc_id", "")) in doc_id_filter
        ]
        if not candidates:
            return []

        docs_tokens = [_tokenize(str(item.get("text", ""))) for item in candidates]
        doc_lens = [len(toks) for toks in docs_tokens]
        avg_len = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
        if avg_len == 0:
            return []

        df: Counter[str] = Counter()
        for toks in docs_tokens:
            for tok in set(toks):
                df[tok] += 1

        k1, b = 1.5, 0.75
        n_docs = len(candidates)
        scored: list[tuple[float, int, dict[str, object]]] = []

        for idx, (item, toks, dl) in enumerate(zip(candidates, docs_tokens, doc_lens, strict=True)):
            tf = Counter(toks)
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                term_df = df.get(term, 0)
                idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / avg_len))
                score += idf * (freq * (k1 + 1.0)) / denom
            if score > 0:
                scored.append((score, -idx, item))

        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        results: list[dict[str, object]] = []
        for score, _neg_idx, item in scored[:top_k]:
            record = {k: v for k, v in item.items() if k != "vector"}
            record["score"] = round(float(score), 4)
            results.append(record)
        return results

    def search(
        self,
        query: str,
        query_vector: list[float] | None = None,
        embed_model: str = "",
        top_k: int = DEFAULT_TOP_K,
        provider: str | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> list[dict[str, object]]:
        """Retrieve up to `top_k` relevant chunks with preserved page references.

        - If `doc_ids` is provided and non-empty, only chunks from those document IDs are searched.
        - If `query_vector` and `embed_model` are provided, runs FAISS similarity search.
        - Otherwise, if `provider` is given (e.g. `"auto"`), embeds `query` using
          `embeddings.embed_query()` and runs FAISS similarity search.
        - Falls back to BM25 keyword search if embeddings are unavailable.
        """
        if not self.items or top_k <= 0:
            return []

        cleaned_query = query.strip() if isinstance(query, str) else ""
        if not cleaned_query and query_vector is None:
            return []

        doc_id_filter = (
            frozenset(str(d) for d in doc_ids if str(d).strip())
            if doc_ids
            else None
        )
        if doc_id_filter is not None and not doc_id_filter:
            doc_id_filter = None

        # Optionally generate the query embedding via embeddings.py when caller didn't pass one.
        if query_vector is None and provider is not None and cleaned_query:
            try:
                embedded_q = embed_query(cleaned_query, provider=provider)
                if embedded_q is not None:
                    embed_model, query_vector = embedded_q
            except EmbeddingError:
                query_vector = None

        if query_vector is not None and embed_model:
            vector_hits = self._vector_search(query_vector, embed_model, top_k, doc_id_filter)
            if vector_hits:
                return vector_hits

        if not cleaned_query:
            return []

        return self._keyword_search(cleaned_query, top_k, doc_id_filter)

    def stats(self) -> dict[str, object]:
        """Return summary statistics about the stored chunks and search backend."""
        embedded_count = sum(1 for item in self.items if isinstance(item.get("vector"), list))
        return {
            "total_chunks": len(self.items),
            "embedded_chunks": embedded_count,
            "embed_model": self.embed_model,
            "backend": "faiss" if self.using_faiss else "numpy-cosine",
        }
