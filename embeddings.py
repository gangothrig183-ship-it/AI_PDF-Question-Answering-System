"""Generate, validate, and cache text embeddings for PDF chunks and user questions."""

from __future__ import annotations

import hashlib
import math
import os
from collections import OrderedDict
from threading import Lock
from typing import Sequence

import httpx

DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_OPENAI_EMBED_MODEL = "text-embedding-3-small"

VALID_PROVIDERS = frozenset({"auto", "gemini", "openai", "extractive"})
VALID_TASK_TYPES = frozenset({"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"})

GEMINI_BATCH_SIZE = 50
OPENAI_BATCH_SIZE = 64
DEFAULT_TIMEOUT_SECONDS = 60.0
MAX_CACHE_ENTRIES = 2048


class EmbeddingError(ValueError):
    """Raised when embedding inputs, API calls, or returned vectors are invalid."""


class _EmbeddingCache:
    """Thread-safe LRU cache that avoids re-embedding identical text."""

    def __init__(self, max_size: int = MAX_CACHE_ENTRIES) -> None:
        self._max_size = max_size
        self._entries: OrderedDict[tuple[str, str, str], list[float]] = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, str, str]) -> list[float] | None:
        with self._lock:
            vec = self._entries.get(key)
            if vec is None:
                self.misses += 1
                return None
            # Mark as recently used and return a copy so callers cannot mutate the cache.
            self._entries.move_to_end(key)
            self.hits += 1
            return list(vec)

    def put(self, key: tuple[str, str, str], vector: list[float]) -> None:
        with self._lock:
            self._entries[key] = list(vector)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._entries),
                "max_size": self._max_size,
                "hits": self.hits,
                "misses": self.misses,
            }


_CACHE = _EmbeddingCache()


def _gemini_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def _openai_key() -> str:
    return os.getenv("OPENAI_API_KEY", "").strip()


def _cache_key(model_label: str, task_type: str, text: str) -> tuple[str, str, str]:
    """Build a deterministic cache key for a piece of text.

    Gemini produces different vectors for documents vs queries, so task_type is included.
    OpenAI uses the same vector space regardless of task_type, so we share one cache entry.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    scope = task_type if model_label.startswith("gemini:") else "default"
    return (model_label, scope, digest)


def _redact_secrets(message: str) -> str:
    """Ensure API keys can never leak inside embedding error messages."""
    redacted = message
    for secret in (_gemini_key(), _openai_key()):
        if secret and len(secret) >= 4:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _extract_error_message(response: httpx.Response, provider: str) -> str:
    """Pull a readable, redacted error message from a failed provider HTTP response."""
    status = response.status_code
    if status in (401, 403):
        return (
            f"Invalid or unauthorized {provider} API key (HTTP {status}). "
            "Please check your key in the .env file."
        )
    if status == 429:
        return (
            f"{provider} API rate limit or quota exceeded (HTTP 429). "
            "Please wait a moment or check your usage quota."
        )

    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and err.get("message"):
                return _redact_secrets(f"{provider} API error ({status}): {err['message']}")
            if isinstance(err, str):
                return _redact_secrets(f"{provider} API error ({status}): {err}")
            if payload.get("message"):
                return _redact_secrets(f"{provider} API error ({status}): {payload['message']}")
    except Exception:
        pass
    snippet = response.text.strip()[:250]
    return _redact_secrets(f"{provider} API error ({status}): {snippet or response.reason_phrase}")


def _validate_texts(texts: Sequence[str]) -> list[str]:
    """Validate and strip a batch of input strings before calling any API."""
    if not isinstance(texts, (list, tuple)):
        raise EmbeddingError(
            "texts must be a list or tuple of strings (not a bare string or None)."
        )
    if len(texts) == 0:
        raise EmbeddingError("texts cannot be empty.")

    cleaned: list[str] = []
    for index, item in enumerate(texts):
        if not isinstance(item, str):
            raise EmbeddingError(
                f"Item at index {index} must be a string, got {type(item).__name__}."
            )
        stripped = item.strip()
        if not stripped:
            raise EmbeddingError(f"Text at index {index} is empty or whitespace only.")
        cleaned.append(stripped)

    return cleaned


def _validate_vectors(vectors: list[object], expected_count: int) -> list[list[float]]:
    """Verify returned vectors are non-empty, finite float lists with matching dimensions."""
    if len(vectors) != expected_count:
        raise EmbeddingError(
            f"Expected {expected_count} embedding vector(s), but received {len(vectors)}."
        )

    validated: list[list[float]] = []
    expected_dim: int | None = None

    for idx, raw_vec in enumerate(vectors):
        if not isinstance(raw_vec, list) or len(raw_vec) == 0:
            raise EmbeddingError(f"Embedding vector at index {idx} is empty or invalid.")

        if expected_dim is None:
            expected_dim = len(raw_vec)
        elif len(raw_vec) != expected_dim:
            raise EmbeddingError(
                f"Dimension mismatch at index {idx}: expected {expected_dim}, got {len(raw_vec)}."
            )

        converted: list[float] = []
        for value in raw_vec:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingError(f"Embedding vector at index {idx} contains a non-numeric value.")
            number = float(value)
            if not math.isfinite(number):
                raise EmbeddingError(f"Embedding vector at index {idx} contains NaN or Infinity.")
            converted.append(number)

        validated.append(converted)

    return validated


def get_embedding_provider(preferred: str = "auto") -> str | None:
    """Return the active embedding provider ('gemini', 'openai', or None)."""
    if not isinstance(preferred, str):
        return None
    pref = preferred.lower().strip()
    if pref == "gemini" and _gemini_key():
        return "gemini"
    if pref == "openai" and _openai_key():
        return "openai"
    if pref == "auto":
        if _gemini_key():
            return "gemini"
        if _openai_key():
            return "openai"
    return None


def get_embedding_model_label(preferred: str = "auto") -> str | None:
    """Return '<provider>:<model>' for the active provider, or None if unavailable."""
    active = get_embedding_provider(preferred)
    if active == "gemini":
        model = os.getenv("GEMINI_EMBED_MODEL", DEFAULT_GEMINI_EMBED_MODEL).strip() or DEFAULT_GEMINI_EMBED_MODEL
        return f"gemini:{model}"
    if active == "openai":
        model = os.getenv("OPENAI_EMBED_MODEL", DEFAULT_OPENAI_EMBED_MODEL).strip() or DEFAULT_OPENAI_EMBED_MODEL
        return f"openai:{model}"
    return None


def are_embeddings_compatible(
    doc_model: str,
    query_model: str,
    doc_vector: list[float],
    query_vector: list[float],
) -> bool:
    """Check that document and query vectors share the exact same model and dimension."""
    if not doc_model or doc_model != query_model:
        return False
    if not doc_vector or not query_vector:
        return False
    return len(doc_vector) == len(query_vector)


def clear_embedding_cache() -> None:
    """Clear all cached embeddings and reset hit/miss counters."""
    _CACHE.clear()


def get_cache_stats() -> dict[str, int]:
    """Return cache size, capacity, hit count, and miss count."""
    return _CACHE.stats()


def _fetch_gemini_batch(
    client: httpx.Client,
    model: str,
    api_key: str,
    batch: list[str],
    task_type: str,
) -> list[list[float]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    headers = {"x-goog-api-key": api_key}
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
            }
            for text in batch
        ]
    }
    response = client.post(url, headers=headers, json=payload)
    if response.status_code >= 400:
        raise EmbeddingError(_extract_error_message(response, "Gemini"))

    try:
        data = response.json()
        raw_vectors = [item["values"] for item in data["embeddings"]]
    except Exception as exc:
        raise EmbeddingError("Gemini returned an unexpected embedding response format.") from exc

    return _validate_vectors(raw_vectors, expected_count=len(batch))


def _fetch_openai_batch(
    client: httpx.Client,
    model: str,
    api_key: str,
    batch: list[str],
) -> list[list[float]]:
    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = client.post(url, headers=headers, json={"model": model, "input": batch})
    if response.status_code >= 400:
        raise EmbeddingError(_extract_error_message(response, "OpenAI"))

    try:
        data = response.json()
        ordered = sorted(data["data"], key=lambda item: item["index"])
        raw_vectors = [item["embedding"] for item in ordered]
    except Exception as exc:
        raise EmbeddingError("OpenAI returned an unexpected embedding response format.") from exc

    return _validate_vectors(raw_vectors, expected_count=len(batch))


def create_embeddings(
    texts: Sequence[str],
    provider: str = "auto",
    task_type: str = "RETRIEVAL_DOCUMENT",
    use_cache: bool = True,
) -> tuple[str, list[list[float]]] | None:
    """Create embedding vectors for a list of strings (PDF chunks or user questions).

    Returns (provider_model_label, vectors) in the exact same order as `texts`,
    or None if no embedding API key is configured (or provider is 'extractive').
    """
    if not isinstance(provider, str) or provider.lower().strip() not in VALID_PROVIDERS:
        raise EmbeddingError(
            f"Unsupported embedding provider '{provider}'. "
            f"Choose one of: {', '.join(sorted(VALID_PROVIDERS))}."
        )
    if task_type not in VALID_TASK_TYPES:
        raise EmbeddingError(
            f"Unsupported task_type '{task_type}'. "
            f"Choose one of: {', '.join(sorted(VALID_TASK_TYPES))}."
        )

    cleaned_texts = _validate_texts(texts)

    model_label = get_embedding_model_label(provider)
    if model_label is None:
        return None

    active_provider, model_name = model_label.split(":", 1)

    # Serve any already-cached texts without calling the API again.
    results: list[list[float] | None] = [None] * len(cleaned_texts)
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    missing_keys: list[tuple[str, str, str]] = []

    for idx, text in enumerate(cleaned_texts):
        key = _cache_key(model_label, task_type, text)
        cached_vec = _CACHE.get(key) if use_cache else None
        if cached_vec is not None:
            results[idx] = cached_vec
        else:
            missing_indices.append(idx)
            missing_texts.append(text)
            missing_keys.append(key)

    if missing_texts:
        fetched_vectors: list[list[float]] = []
        batch_size = GEMINI_BATCH_SIZE if active_provider == "gemini" else OPENAI_BATCH_SIZE
        api_key = _gemini_key() if active_provider == "gemini" else _openai_key()

        try:
            with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
                for start in range(0, len(missing_texts), batch_size):
                    batch = missing_texts[start : start + batch_size]
                    if active_provider == "gemini":
                        batch_vecs = _fetch_gemini_batch(client, model_name, api_key, batch, task_type)
                    else:
                        batch_vecs = _fetch_openai_batch(client, model_name, api_key, batch)
                    fetched_vectors.extend(batch_vecs)
        except EmbeddingError:
            raise
        except httpx.TimeoutException as exc:
            raise EmbeddingError(
                f"{active_provider.title()} embedding request timed out. Please try again."
            ) from exc
        except httpx.RequestError as exc:
            raise EmbeddingError(
                _redact_secrets(f"Network error contacting {active_provider.title()} embeddings API: {exc}")
            ) from exc

        for idx, key, vec in zip(missing_indices, missing_keys, fetched_vectors, strict=True):
            results[idx] = vec
            if use_cache:
                _CACHE.put(key, vec)

    # Confirm all vectors (cached + freshly fetched) share one consistent dimension.
    final_vectors = _validate_vectors(results, expected_count=len(cleaned_texts))
    return model_label, final_vectors


def embed_documents(
    chunks: Sequence[str],
    provider: str = "auto",
    use_cache: bool = True,
) -> tuple[str, list[list[float]]] | None:
    """Convenience helper to embed PDF text chunks."""
    return create_embeddings(
        chunks,
        provider=provider,
        task_type="RETRIEVAL_DOCUMENT",
        use_cache=use_cache,
    )


def embed_query(
    question: str,
    provider: str = "auto",
    use_cache: bool = True,
) -> tuple[str, list[float]] | None:
    """Convenience helper to embed a single user question."""
    if not isinstance(question, str):
        raise EmbeddingError(f"question must be a string, got {type(question).__name__}.")
    result = create_embeddings(
        [question],
        provider=provider,
        task_type="RETRIEVAL_QUERY",
        use_cache=use_cache,
    )
    if result is None:
        return None
    model_label, vectors = result
    return model_label, vectors[0]
