from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ProviderMode = Literal["auto", "gemini", "openai", "ollama", "extractive"]

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_env_defaults() -> None:
    load_dotenv(BASE_DIR / ".env", override=False)


class AppSettings(BaseModel):
    llm_provider: ProviderMode = "auto"

    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.8-flash"
    gemini_embed_model: str = "gemini-embedding-001"

    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"

    data_dir: str = "data"
    max_upload_mb: int = Field(default=50, ge=1, le=200)
    chunk_size: int = Field(default=1100, ge=300, le=4000)
    chunk_overlap: int = Field(default=180, ge=0, le=800)
    top_k: int = Field(default=6, ge=1, le=20)

    def resolve_data_dir(self) -> Path:
        path = Path(self.data_dir)
        if not path.is_absolute():
            path = BASE_DIR / path
        path.mkdir(parents=True, exist_ok=True)
        (path / "uploads").mkdir(parents=True, exist_ok=True)
        return path

    def settings_file(self) -> Path:
        return self.resolve_data_dir() / "settings.json"

    def resolve_active_provider(self) -> Literal["gemini", "openai", "ollama", "extractive"]:
        if self.llm_provider == "gemini" and self.gemini_api_key.strip():
            return "gemini"
        if self.llm_provider == "openai" and self.openai_api_key.strip():
            return "openai"
        if self.llm_provider == "ollama":
            return "ollama"
        if self.llm_provider == "extractive":
            return "extractive"
        # Auto mode selects the first configured cloud key, otherwise extractive
        # (Ollama can be selected explicitly to avoid slow connection probes).
        if self.gemini_api_key.strip():
            return "gemini"
        if self.openai_api_key.strip():
            return "openai"
        return "extractive"


def _mask_key(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "•" * len(cleaned)
    return f"{cleaned[:4]}••••{cleaned[-4:]}"


class PublicSettingsView(BaseModel):
    llm_provider: ProviderMode
    active_provider: Literal["gemini", "openai", "ollama", "extractive"]

    has_gemini_key: bool
    gemini_key_masked: str
    gemini_chat_model: str
    gemini_embed_model: str

    has_openai_key: bool
    openai_key_masked: str
    openai_chat_model: str
    openai_embed_model: str

    ollama_base_url: str
    ollama_chat_model: str
    ollama_embed_model: str

    max_upload_mb: int
    chunk_size: int
    chunk_overlap: int
    top_k: int


class SettingsUpdateRequest(BaseModel):
    llm_provider: ProviderMode | None = None

    gemini_api_key: str | None = None
    clear_gemini_key: bool = False
    gemini_chat_model: str | None = None
    gemini_embed_model: str | None = None

    openai_api_key: str | None = None
    clear_openai_key: bool = False
    openai_chat_model: str | None = None
    openai_embed_model: str | None = None

    ollama_base_url: str | None = None
    ollama_chat_model: str | None = None
    ollama_embed_model: str | None = None

    top_k: int | None = Field(default=None, ge=1, le=20)
    chunk_size: int | None = Field(default=None, ge=300, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=800)


def to_public_view(settings: AppSettings) -> PublicSettingsView:
    return PublicSettingsView(
        llm_provider=settings.llm_provider,
        active_provider=settings.resolve_active_provider(),
        has_gemini_key=bool(settings.gemini_api_key.strip()),
        gemini_key_masked=_mask_key(settings.gemini_api_key),
        gemini_chat_model=settings.gemini_chat_model,
        gemini_embed_model=settings.gemini_embed_model,
        has_openai_key=bool(settings.openai_api_key.strip()),
        openai_key_masked=_mask_key(settings.openai_api_key),
        openai_chat_model=settings.openai_chat_model,
        openai_embed_model=settings.openai_embed_model,
        ollama_base_url=settings.ollama_base_url,
        ollama_chat_model=settings.ollama_chat_model,
        ollama_embed_model=settings.ollama_embed_model,
        max_upload_mb=settings.max_upload_mb,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
    )


def load_settings() -> AppSettings:
    _load_env_defaults()

    env_provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    if env_provider not in {"auto", "gemini", "openai", "ollama", "extractive"}:
        env_provider = "auto"

    settings = AppSettings(
        llm_provider=env_provider,  # type: ignore[arg-type]
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash",
        gemini_embed_model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001",
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        openai_embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small").strip() or "text-embedding-3-small",
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/") or "http://localhost:11434",
        ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.2").strip() or "llama3.2",
        ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip() or "nomic-embed-text",
        data_dir=os.getenv("DATA_DIR", "data").strip() or "data",
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "50")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1100")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "180")),
        top_k=int(os.getenv("TOP_K", "6")),
    )

    override_path = settings.settings_file()
    if override_path.exists():
        try:
            saved = json.loads(override_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                merged = settings.model_dump()
                for key, value in saved.items():
                    if key in merged and value is not None:
                        merged[key] = value
                settings = AppSettings.model_validate(merged)
        except Exception:
            pass

    return settings


def save_settings(settings: AppSettings) -> None:
    path = settings.settings_file()
    path.write_text(settings.model_dump_json(indent=2), encoding="utf-8")


def apply_settings_update(settings: AppSettings, update: SettingsUpdateRequest) -> AppSettings:
    data = settings.model_dump()

    if update.llm_provider is not None:
        data["llm_provider"] = update.llm_provider

    if update.clear_gemini_key:
        data["gemini_api_key"] = ""
    elif update.gemini_api_key is not None and update.gemini_api_key.strip():
        data["gemini_api_key"] = update.gemini_api_key.strip()

    if update.gemini_chat_model is not None and update.gemini_chat_model.strip():
        data["gemini_chat_model"] = update.gemini_chat_model.strip()
    if update.gemini_embed_model is not None and update.gemini_embed_model.strip():
        data["gemini_embed_model"] = update.gemini_embed_model.strip()

    if update.clear_openai_key:
        data["openai_api_key"] = ""
    elif update.openai_api_key is not None and update.openai_api_key.strip():
        data["openai_api_key"] = update.openai_api_key.strip()

    if update.openai_chat_model is not None and update.openai_chat_model.strip():
        data["openai_chat_model"] = update.openai_chat_model.strip()
    if update.openai_embed_model is not None and update.openai_embed_model.strip():
        data["openai_embed_model"] = update.openai_embed_model.strip()

    if update.ollama_base_url is not None and update.ollama_base_url.strip():
        data["ollama_base_url"] = update.ollama_base_url.strip().rstrip("/")
    if update.ollama_chat_model is not None and update.ollama_chat_model.strip():
        data["ollama_chat_model"] = update.ollama_chat_model.strip()
    if update.ollama_embed_model is not None and update.ollama_embed_model.strip():
        data["ollama_embed_model"] = update.ollama_embed_model.strip()

    if update.top_k is not None:
        data["top_k"] = update.top_k
    if update.chunk_size is not None:
        data["chunk_size"] = update.chunk_size
    if update.chunk_overlap is not None:
        data["chunk_overlap"] = min(update.chunk_overlap, data["chunk_size"] // 2)

    updated = AppSettings.model_validate(data)
    save_settings(updated)
    return updated
