from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    page_number: int
    chunk_index: int
    text: str


def clean_text(raw: str) -> str:
    """Normalize whitespace and broken hyphenations extracted from PDFs."""
    text = raw.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Re-join line-break hyphenated words like "architec-\nture"
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Collapse excessive spaces/tabs within lines
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into paragraph break
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_bytes: bytes) -> tuple[int, list[PageText]]:
    """Extract cleaned text per 1-indexed page from raw PDF bytes."""
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Uploaded file is not a valid PDF document.")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("This PDF is password-protected and cannot be read.") from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError("This PDF contains no pages.")

    pages: list[PageText] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""
        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append(PageText(page_number=idx, text=cleaned))

    return page_count, pages


def _split_long_block(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    total = len(text)
    while start < total:
        end = min(total, start + chunk_size)
        if end < total:
            # Prefer snapping to sentence, newline, or word boundary in the last 25% of the window.
            search_from = start + int(chunk_size * 0.72)
            window = text[search_from:end]
            split_at = -1
            for sep in ("\n\n", ". ", "? ", "! ", "; ", "\n", " "):
                pos = window.rfind(sep)
                if pos != -1:
                    split_at = search_from + pos + len(sep)
                    break
            if split_at > start:
                end = split_at

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
) -> list[TextChunk]:
    """Chunk each PDF page while preserving exact page attribution."""
    overlap = min(max(chunk_overlap, 0), max(0, chunk_size // 2))
    results: list[TextChunk] = []
    global_index = 0

    for page in pages:
        paragraphs = [p.strip() for p in page.text.split("\n\n") if p.strip()]
        if not paragraphs:
            continue

        buffer = ""
        for para in paragraphs:
            if len(para) > chunk_size:
                if buffer:
                    results.append(
                        TextChunk(
                            page_number=page.page_number,
                            chunk_index=global_index,
                            text=buffer.strip(),
                        )
                    )
                    global_index += 1
                    buffer = ""
                for piece in _split_long_block(para, chunk_size, overlap):
                    results.append(
                        TextChunk(
                            page_number=page.page_number,
                            chunk_index=global_index,
                            text=piece,
                        )
                    )
                    global_index += 1
                continue

            candidate = f"{buffer}\n\n{para}" if buffer else para
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    results.append(
                        TextChunk(
                            page_number=page.page_number,
                            chunk_index=global_index,
                            text=buffer.strip(),
                        )
                    )
                    global_index += 1
                    tail = buffer[-overlap:].strip() if overlap > 0 else ""
                    if tail and len(tail) + len(para) + 2 <= chunk_size:
                        buffer = f"{tail}\n\n{para}"
                    else:
                        buffer = para
                else:
                    buffer = para

        if buffer.strip():
            results.append(
                TextChunk(
                    page_number=page.page_number,
                    chunk_index=global_index,
                    text=buffer.strip(),
                )
            )
            global_index += 1

    return results
