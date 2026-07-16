"""Route resumes to native text extraction or OCR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from config import settings
from extractors.ocr_extractor import extract_text_with_ocr
from extractors.text_extractor import extract_native_text


@dataclass
class ExtractionResult:
    path: str
    text: str
    method: str  # "native" | "ocr" | "native+ocr"
    char_count: int


def extract_resume_text(path: str | Path) -> ExtractionResult:
    """
    Fast path: native PyMuPDF / DOCX text.
    Slow path: OCR (Tesseract by default, optional Paddle) when scanned.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Resume not found: {file_path}")

    native_text, needs_ocr = extract_native_text(file_path)
    if not needs_ocr and len(native_text) >= settings.min_text_chars:
        return ExtractionResult(
            path=str(file_path),
            text=native_text,
            method="native",
            char_count=len(native_text),
        )

    ocr_text = ""
    if file_path.suffix.lower() in {
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".tif",
        ".tiff",
        ".bmp",
    }:
        ocr_text = extract_text_with_ocr(file_path)

    if native_text and ocr_text:
        merged = f"{native_text}\n{ocr_text}".strip()
        method = "native+ocr"
        text = merged
    elif ocr_text:
        method = "ocr"
        text = ocr_text
    else:
        method = "native"
        text = native_text

    return ExtractionResult(
        path=str(file_path),
        text=text,
        method=method,
        char_count=len(text),
    )
