"""Tesseract OCR extraction for scanned resume pages."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from config import settings

_tesseract_ready = False


def _guess_tessdata_prefix() -> str | None:
    """Locate conda / system tessdata so eng.traineddata can load."""
    if os.getenv("TESSDATA_PREFIX"):
        return os.environ["TESSDATA_PREFIX"]

    which = shutil.which("tesseract")
    candidates: list[Path] = []
    if which:
        bin_dir = Path(which).resolve().parent
        # conda-forge: .../Library/bin/tesseract.exe -> .../share/tessdata
        candidates.extend(
            [
                bin_dir.parent.parent / "share" / "tessdata",
                bin_dir.parent / "share" / "tessdata",
                bin_dir / "tessdata",
            ]
        )
    env_root = Path(os.environ.get("CONDA_PREFIX", ""))
    if env_root.is_dir():
        candidates.append(env_root / "share" / "tessdata")
    candidates.append(Path(r"C:\Program Files\Tesseract-OCR\tessdata"))
    for path in candidates:
        if (path / "eng.traineddata").is_file():
            return str(path)
    return None


def _configure_tesseract() -> None:
    """Point pytesseract at the binary (conda / PATH / common Windows installs)."""
    global _tesseract_ready
    if _tesseract_ready:
        return

    import pytesseract

    found = shutil.which("tesseract")
    if not found:
        candidates = [
            Path(settings.tesseract_cmd) if settings.tesseract_cmd else None,
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        ]
        for candidate in candidates:
            if candidate and candidate.is_file():
                found = str(candidate)
                break

    if found:
        pytesseract.pytesseract.tesseract_cmd = found
    elif settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    tessdata = _guess_tessdata_prefix()
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = tessdata

    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Tesseract OCR is not available. Install it (e.g. "
            "`conda install -c conda-forge tesseract`) and/or set TESSERACT_CMD "
            "to the tesseract.exe path. Also ensure eng.traineddata is available "
            "(set TESSDATA_PREFIX)."
        ) from exc
    _tesseract_ready = True


def _page_to_pil(page: fitz.Page, zoom: float = 2.0) -> Image.Image:
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _ocr_image(image: Image.Image) -> str:
    import pytesseract

    _configure_tesseract()
    lang = settings.tesseract_lang
    # PSM 6 = assume a uniform block of text (good for resume pages).
    config = "--psm 6"
    text = pytesseract.image_to_string(image, lang=lang, config=config)
    return (text or "").strip()


def extract_text_with_tesseract(path: Path) -> str:
    """OCR a scanned PDF or image with Tesseract."""
    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}:
        return _ocr_image(Image.open(path).convert("RGB"))

    if suffix != ".pdf":
        raise ValueError(f"Tesseract OCR supports PDF/images, got {suffix}")

    parts: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            parts.append(_ocr_image(_page_to_pil(page)))
    return "\n".join(p for p in parts if p).strip()
