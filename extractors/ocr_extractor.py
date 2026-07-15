"""PaddleOCR extraction for scanned resume pages."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import fitz  # PyMuPDF
import numpy as np
from PIL import Image

from config import settings

_ocr_lock = Lock()
_ocr_engine = None


def get_ocr_engine():
    """Lazy-load a single shared PaddleOCR instance (warm model = faster)."""
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine

    with _ocr_lock:
        if _ocr_engine is not None:
            return _ocr_engine

        from paddleocr import PaddleOCR

        # PaddleOCR kwargs differ across 2.x / 3.x — try common combinations.
        attempts = [
            {
                "use_angle_cls": True,
                "lang": settings.ocr_lang,
                "use_gpu": settings.ocr_use_gpu,
                "show_log": False,
            },
            {
                "use_angle_cls": True,
                "lang": settings.ocr_lang,
                "show_log": False,
            },
            {"lang": settings.ocr_lang},
        ]
        last_error: Exception | None = None
        for kwargs in attempts:
            try:
                _ocr_engine = PaddleOCR(**kwargs)
                return _ocr_engine
            except TypeError as exc:
                last_error = exc
        raise RuntimeError(f"Failed to init PaddleOCR: {last_error}")


def _page_to_image(page: fitz.Page, zoom: float = 2.0) -> np.ndarray:
    """Render a PDF page to an RGB numpy array for OCR."""
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return np.array(image)


def _ocr_image(image: np.ndarray) -> str:
    engine = get_ocr_engine()
    result = engine.ocr(image, cls=True)
    lines: list[str] = []
    if not result:
        return ""
    for block in result:
        if not block:
            continue
        for line in block:
            # line = [box, (text, confidence)]
            if line and len(line) >= 2 and line[1]:
                lines.append(str(line[1][0]))
    return "\n".join(lines).strip()


def extract_text_with_ocr(path: Path) -> str:
    """
    OCR a scanned PDF (or image-like PDF) using PaddleOCR.

    Pages are rendered with PyMuPDF, then OCR'd. The OCR engine is kept warm.
    """
    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}:
        image = np.array(Image.open(path).convert("RGB"))
        return _ocr_image(image)

    if suffix != ".pdf":
        raise ValueError(f"OCR path currently supports PDF/images, got {suffix}")

    parts: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            parts.append(_ocr_image(_page_to_image(page)))
    return "\n".join(p for p in parts if p).strip()
