"""Clean extracted PDF text and split it into overlapping, page-referenced chunks."""

from __future__ import annotations

import re

# Default settings tuned for RAG search and LLM context windows.
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


def clean_text(text: str) -> str:
    """Clean unnecessary spaces, tabs, hyphen line-breaks, and extra blank lines."""
    if not text:
        return ""

    # Replace null bytes and normalize Windows/old Mac line endings to '\n'.
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")

    # Join words split across lines with a hyphen, e.g. "docu-\nment" -> "document".
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    # Collapse repeated spaces/tabs and strip leading/trailing spaces on every line.
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(cleaned_lines)

    # Collapse 3 or more consecutive newlines down to a single blank line (paragraph break).
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split cleaned text into smaller overlapping chunks.

    Tries to break on natural boundaries (paragraph, sentence, or space)
    so words and thoughts are not cut awkwardly in half.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    total = len(cleaned)

    while start < total:
        end = min(total, start + chunk_size)

        if end < total:
            # Look in the last 30% of the chunk window for a clean breakpoint.
            search_from = start + int(chunk_size * 0.7)
            window = cleaned[search_from:end]
            for separator in ("\n\n", ". ", "? ", "! ", "; ", "\n", " "):
                pos = window.rfind(separator)
                if pos != -1:
                    end = search_from + pos + len(separator)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break

        # Move forward while keeping `chunk_overlap` characters from the previous chunk.
        next_start = max(end - chunk_overlap, start + 1)
        # Avoid starting the next chunk in the middle of a word when possible.
        if next_start > 0 and next_start < total and not cleaned[next_start - 1].isspace():
            space_after = cleaned.find(" ", next_start, end)
            if space_after != -1 and space_after + 1 < end:
                next_start = space_after + 1
        start = next_start

    return chunks


def process_pages(
    pages: list[dict[str, object]],
    source_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, object]]:
    """Convert extracted PDF pages into chunk dictionaries with page references.

    Each returned item has:
    - chunk_index: 0-based position of the chunk within the document
    - source: PDF filename
    - page: 1-based page number where this chunk came from
    - text: cleaned chunk content
    """
    processed_chunks: list[dict[str, object]] = []
    chunk_index = 0

    for page_record in pages:
        page_number = int(page_record["page"])
        raw_text = str(page_record.get("text", ""))
        page_chunks = split_into_chunks(
            raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_text in page_chunks:
            processed_chunks.append(
                {
                    "chunk_index": chunk_index,
                    "source": source_name,
                    "page": page_number,
                    "text": chunk_text,
                }
            )
            chunk_index += 1

    return processed_chunks
