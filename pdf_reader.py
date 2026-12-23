"""Read and extract page-numbered text from PDF files using PyMuPDF."""

from __future__ import annotations

import pymupdf


class PDFReadError(Exception):
    """Raised when a PDF file is empty, invalid, corrupted, or locked."""


def extract_pdf_data(file_bytes: bytes) -> dict[str, object]:
    """Extract text and helpful status info from every page of a PDF.

    Returns a dictionary with:
    - total_pages: total number of pages in the PDF
    - pages: list of {"page": int, "text": str} for pages containing text
    - empty_pages: list of page numbers that had no extractable text
    - is_empty_or_scanned: True if no text was found on any page
    - message: helpful warning message if pages are empty or scanned
    """
    if not file_bytes:
        raise PDFReadError("The uploaded file is empty. Please upload a valid PDF.")

    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFReadError("This file is not a valid PDF. Please upload a real .pdf file.")

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFReadError(
            "Could not open this PDF. The file may be corrupted or unsupported."
        ) from exc

    with doc:
        if doc.needs_pass:
            raise PDFReadError(
                "This PDF is password-protected. Please unlock it and upload again."
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise PDFReadError("This PDF contains 0 pages.")

        pages: list[dict[str, object]] = []
        empty_pages: list[int] = []

        for page_number, page in enumerate(doc, start=1):
            try:
                text = (page.get_text("text") or "").strip()
            except Exception:
                text = ""

            if text:
                pages.append({"page": page_number, "text": text})
            else:
                empty_pages.append(page_number)

    if not pages:
        return {
            "total_pages": total_pages,
            "pages": [],
            "empty_pages": empty_pages,
            "is_empty_or_scanned": True,
            "message": (
                "No readable text was found in this PDF. "
                "It may be empty or a scanned (image-only) document that needs OCR."
            ),
        }

    message = ""
    if empty_pages:
        page_list = ", ".join(str(num) for num in empty_pages)
        message = (
            f"Note: No text was found on page(s) {page_list}. "
            "Those pages may be blank or scanned images."
        )

    return {
        "total_pages": total_pages,
        "pages": pages,
        "empty_pages": empty_pages,
        "is_empty_or_scanned": False,
        "message": message,
    }


def read_pdf_pages(file_bytes: bytes) -> list[dict[str, object]]:
    """Return only the list of extracted pages with page numbers and text."""
    return list(extract_pdf_data(file_bytes)["pages"])


def format_extracted_text(pages: list[dict[str, object]]) -> str:
    """Format extracted pages into a single readable string with page numbers."""
    sections = [f"--- Page {page['page']} ---\n{page['text']}" for page in pages]
    return "\n\n".join(sections)


def read_pdf_text(file_bytes: bytes) -> str:
    """Extract and return all text from a PDF with page number headings."""
    return format_extracted_text(read_pdf_pages(file_bytes))
