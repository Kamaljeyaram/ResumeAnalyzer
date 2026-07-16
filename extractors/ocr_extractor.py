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

        device = "gpu" if settings.ocr_use_gpu else "cpu"

        # PaddleOCR 2.x vs 3.x use different kwargs.
        # 3.x rejects use_gpu/show_log; on Windows CPU, disable MKLDNN
        # to avoid paddle oneDNN PIR crashes.
        attempts = [
            {
                "lang": settings.ocr_lang,
                "device": device,
                "enable_mkldnn": False,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
            },
            {
                "lang": settings.ocr_lang,
                "device": device,
                "enable_mkldnn": False,
            },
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
            except (TypeError, ValueError) as exc:
                last_error = exc
        raise RuntimeError(f"Failed to init PaddleOCR: {last_error}")


def _page_to_image(page: fitz.Page, zoom: float = 2.0) -> np.ndarray:
    """Render a PDF page to an RGB numpy array for OCR."""
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return np.array(image)


def _lines_from_v3_result(item) -> list[str]:
    """Parse PaddleOCR 3.x predict()/OCRResult into text lines."""
    texts = None
    if hasattr(item, "get"):
        texts = item.get("rec_texts")
    if texts is None and isinstance(item, dict):
        texts = item.get("rec_texts")
    if texts is None and hasattr(item, "json"):
        payload = item.json
        if isinstance(payload, dict):
            texts = payload.get("res", payload).get("rec_texts")
    if not texts:
        return []
    return [str(t).strip() for t in texts if t]


def _lines_from_v2_result(result) -> list[str]:
    """Parse classic PaddleOCR 2.x engine.ocr() nested list output."""
    lines: list[str] = []
    if not result:
        return lines
    for block in result:
        if not block:
            continue
        for line in block:
            # line = [box, (text, confidence)]
            if line and len(line) >= 2 and line[1]:
                lines.append(str(line[1][0]))
    return lines


def _ocr_image(image: np.ndarray) -> str:
    engine = get_ocr_engine()
    lines: list[str] = []

    # PaddleOCR 3.x prefers predict(); ocr() is deprecated and may reject cls=.
    if hasattr(engine, "predict"):
        try:
            for item in engine.predict(image):
                lines.extend(_lines_from_v3_result(item))
            return "\n".join(lines).strip()
        except TypeError:
            pass

    try:
        result = engine.ocr(image)
    except TypeError:
        result = engine.ocr(image, cls=True)
    lines = _lines_from_v2_result(result)
    return "\n".join(lines).strip()


def extract_text_with_paddle(path: Path) -> str:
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


def extract_text_with_ocr(path: Path) -> str:
    """
    OCR dispatcher.

    OCR_ENGINE=tesseract (default) | paddle | auto
    auto tries Tesseract first, then PaddleOCR if text is too short.
    """
    engine = (settings.ocr_engine or "tesseract").strip().lower()
    if engine == "paddle":
        return extract_text_with_paddle(path)

    if engine == "tesseract":
        from extractors.tesseract_extractor import extract_text_with_tesseract

        return extract_text_with_tesseract(path)

    # auto: prefer Tesseract; fall back to Paddle when little text is recovered.
    from extractors.tesseract_extractor import extract_text_with_tesseract

    text = ""
    tesseract_error: Exception | None = None
    try:
        text = extract_text_with_tesseract(path)
    except Exception as exc:  # noqa: BLE001
        tesseract_error = exc

    if len(text) >= settings.min_text_chars:
        return text

    try:
        paddle_text = extract_text_with_paddle(path)
    except Exception as paddle_exc:  # noqa: BLE001
        if text:
            return text
        if tesseract_error is not None:
            raise RuntimeError(
                f"OCR failed (tesseract: {tesseract_error}; paddle: {paddle_exc})"
            ) from paddle_exc
        raise

    return paddle_text if len(paddle_text) >= len(text) else text
