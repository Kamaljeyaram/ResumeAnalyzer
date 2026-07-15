"""Native text extraction from PDF (PyMuPDF) and Word resumes."""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF
from docx import Document

from config import settings

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc"}


def extract_text_from_pdf(path: Path) -> tuple[str, bool]:
    """
    Extract text with PyMuPDF.

    Returns (text, looks_like_scan). A scan heuristic is True when almost
    no text layer exists but the file has page images / large page count.
    """
    text_parts: list[str] = []
    page_count = 0
    has_images = False

    with fitz.open(path) as doc:
        page_count = doc.page_count
        for page in doc:
            page_text = page.get_text("text") or ""
            text_parts.append(page_text)
            if page.get_images(full=True):
                has_images = True

    text = "\n".join(
        f"--- PAGE {i} ---\n{(page_text or '').strip()}"
        for i, page_text in enumerate(text_parts, start=1)
        if (page_text or "").strip()
    ).strip()
    looks_like_scan = len(text) < settings.min_text_chars and (
        has_images or page_count > 0
    )
    return text, looks_like_scan


def extract_text_from_docx(path: Path) -> str:
    """Extract text from .docx via python-docx (and notes via core props fallback)."""
    document = Document(str(path))
    parts: list[str] = []

    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts).strip()


def extract_text_from_doc_legacy(path: Path) -> str:
    """
    Best-effort .doc extraction via PyMuPDF.

    Older .doc files are not a first-class PyMuPDF format; if this fails,
    convert the file to PDF/DOCX externally and retry.
    """
    try:
        with fitz.open(path) as doc:
            return "\n".join((page.get_text("text") or "") for page in doc).strip()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"Cannot read legacy .doc file '{path.name}'. "
            "Convert it to .docx or .pdf and retry."
        ) from exc


def extract_native_text(path: Path) -> tuple[str, bool]:
    """
    Extract text from a resume file.

    Returns (text, needs_ocr). needs_ocr is True when the PDF looks scanned
    or native text is empty.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text, looks_like_scan = extract_text_from_pdf(path)
        return text, looks_like_scan or not text
    if suffix == ".docx":
        text = extract_text_from_docx(path)
        return text, not text
    if suffix == ".doc":
        text = extract_text_from_doc_legacy(path)
        return text, not text
    raise ValueError(f"Unsupported file type: {suffix}")
