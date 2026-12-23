from __future__ import annotations

import httpx

from app.config import AppSettings


class ProviderError(RuntimeError):
    """Raised when an upstream LLM or embedding provider fails."""


def active_chat_label(settings: AppSettings) -> tuple[str, str]:
    provider = settings.resolve_active_provider()
    if provider == "gemini":
        return "gemini", settings.gemini_chat_model
    if provider == "openai":
        return "openai", settings.openai_chat_model
    if provider == "ollama":
        return "ollama", settings.ollama_chat_model
    return "extractive", "local-bm25"


def active_embed_label(settings: AppSettings) -> tuple[str, str] | None:
    provider = settings.resolve_active_provider()
    if provider == "gemini":
        return "gemini", f"gemini:{settings.gemini_embed_model}"
    if provider == "openai":
        return "openai", f"openai:{settings.openai_embed_model}"
    if provider == "ollama":
        return "ollama", f"ollama:{settings.ollama_embed_model}"
    return None


def _extract_http_error(resp: httpx.Response, provider: str) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and err.get("message"):
                return f"{provider} error ({resp.status_code}): {err['message']}"
            if isinstance(err, str):
                return f"{provider} error ({resp.status_code}): {err}"
            if payload.get("message"):
                return f"{provider} error ({resp.status_code}): {payload['message']}"
    except Exception:
        pass
    snippet = resp.text.strip()[:300]
    return f"{provider} error ({resp.status_code}): {snippet or resp.reason_phrase}"


async def embed_texts(
    settings: AppSettings,
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> tuple[str, list[list[float]]] | None:
    """Compute embeddings using the active provider, or None in extractive mode."""
    embed_info = active_embed_label(settings)
    if embed_info is None or not texts:
        return None

    provider, embed_tag = embed_info
    async with httpx.AsyncClient(timeout=60.0) as client:
        if provider == "gemini":
            vectors: list[list[float]] = []
            batch_size = 50
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{settings.gemini_embed_model}:batchEmbedContents"
            )
            headers = {"x-goog-api-key": settings.gemini_api_key.strip()}
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                requests = [
                    {
                        "model": f"models/{settings.gemini_embed_model}",
                        "content": {"parts": [{"text": text}]},
                        "taskType": task_type,
                    }
                    for text in batch
                ]
                resp = await client.post(url, headers=headers, json={"requests": requests})
                if resp.status_code >= 400:
                    raise ProviderError(_extract_http_error(resp, "Gemini"))
                data = resp.json()
                embeddings = data.get("embeddings", [])
                if len(embeddings) != len(batch):
                    raise ProviderError("Gemini returned an unexpected number of embeddings.")
                vectors.extend(item["values"] for item in embeddings)
            return embed_tag, vectors

        if provider == "openai":
            vectors = []
            batch_size = 64
            url = "https://api.openai.com/v1/embeddings"
            headers = {
                "Authorization": f"Bearer {settings.openai_api_key.strip()}",
                "Content-Type": "application/json",
            }
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                resp = await client.post(
                    url,
                    headers=headers,
                    json={"model": settings.openai_embed_model, "input": batch},
                )
                if resp.status_code >= 400:
                    raise ProviderError(_extract_http_error(resp, "OpenAI"))
                data = resp.json()
                ordered = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
                if len(ordered) != len(batch):
                    raise ProviderError("OpenAI returned an unexpected number of embeddings.")
                vectors.extend(item["embedding"] for item in ordered)
            return embed_tag, vectors

        if provider == "ollama":
            url = f"{settings.ollama_base_url.rstrip('/')}/api/embed"
            try:
                resp = await client.post(
                    url,
                    json={"model": settings.ollama_embed_model, "input": texts},
                )
            except httpx.ConnectError as exc:
                raise ProviderError(
                    f"Could not connect to Ollama at {settings.ollama_base_url}. Make sure Ollama is running."
                ) from exc
            if resp.status_code >= 400:
                raise ProviderError(_extract_http_error(resp, "Ollama"))
            data = resp.json()
            embeddings = data.get("embeddings", [])
            if len(embeddings) != len(texts):
                raise ProviderError("Ollama returned an unexpected number of embeddings.")
            return embed_tag, embeddings

    return None


async def generate_answer(
    settings: AppSettings,
    system_prompt: str,
    messages: list[dict[str, str]],
) -> tuple[str, str, str]:
    """Generate an answer using the active LLM provider.

    Returns (provider, model, answer_text).
    """
    provider, model = active_chat_label(settings)
    if provider == "extractive":
        raise ProviderError("No LLM provider is configured.")

    async with httpx.AsyncClient(timeout=90.0) as client:
        if provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{settings.gemini_chat_model}:generateContent"
            )
            headers = {"x-goog-api-key": settings.gemini_api_key.strip()}
            contents = [
                {
                    "role": "model" if msg["role"] == "assistant" else "user",
                    "parts": [{"text": msg["content"]}],
                }
                for msg in messages
            ]
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.2},
            }
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise ProviderError(_extract_http_error(resp, "Gemini"))
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise ProviderError("Gemini returned no answer candidates.")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts).strip()
            if not text:
                raise ProviderError("Gemini returned an empty response.")
            return provider, model, text

        if provider == "openai":
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {settings.openai_api_key.strip()}",
                "Content-Type": "application/json",
            }
            api_messages = [{"role": "system", "content": system_prompt}, *messages]
            payload = {
                "model": settings.openai_chat_model,
                "messages": api_messages,
                "temperature": 0.2,
            }
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise ProviderError(_extract_http_error(resp, "OpenAI"))
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ProviderError("OpenAI returned no answer choices.")
            text = (choices[0].get("message", {}).get("content") or "").strip()
            if not text:
                raise ProviderError("OpenAI returned an empty response.")
            return provider, model, text

        if provider == "ollama":
            url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
            api_messages = [{"role": "system", "content": system_prompt}, *messages]
            try:
                resp = await client.post(
                    url,
                    json={
                        "model": settings.ollama_chat_model,
                        "messages": api_messages,
                        "stream": False,
                        "options": {"temperature": 0.2},
                    },
                )
            except httpx.ConnectError as exc:
                raise ProviderError(
                    f"Could not connect to Ollama at {settings.ollama_base_url}. Make sure Ollama is running."
                ) from exc
            if resp.status_code >= 400:
                raise ProviderError(_extract_http_error(resp, "Ollama"))
            data = resp.json()
            text = (data.get("message", {}).get("content") or "").strip()
            if not text:
                raise ProviderError("Ollama returned an empty response.")
            return provider, model, text

    raise ProviderError(f"Unsupported provider: {provider}")
