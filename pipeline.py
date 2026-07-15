"""End-to-end resume processing pipeline optimized for throughput."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from config import settings
from extractors.router import ExtractionResult, extract_resume_text
from llm.phi4_extractor import extract_fields_with_phi4, warmup_llm
from schemas import ResumeData


@dataclass
class ProcessedResume:
    file: str
    extraction_method: str
    char_count: int
    data: dict[str, Any]
    elapsed_sec: float
    error: str | None = None


def _collect_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    exts = {".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
    files = sorted(
        p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in exts
    )
    return files


def process_one(path: Path, *, run_llm: bool = True) -> ProcessedResume:
    started = time.perf_counter()
    try:
        extraction: ExtractionResult = extract_resume_text(path)
        if run_llm:
            fields: ResumeData = extract_fields_with_phi4(extraction.text)
            data = fields.model_dump()
        else:
            data = {"raw_text": extraction.text}
        return ProcessedResume(
            file=str(path),
            extraction_method=extraction.method,
            char_count=extraction.char_count,
            data=data,
            elapsed_sec=round(time.perf_counter() - started, 3),
        )
    except Exception as exc:  # noqa: BLE001
        return ProcessedResume(
            file=str(path),
            extraction_method="",
            char_count=0,
            data={},
            elapsed_sec=round(time.perf_counter() - started, 3),
            error=str(exc),
        )


def process_resumes(
    input_path: str | Path,
    output_json: str | Path | None = None,
    *,
    max_workers: int | None = None,
    warmup: bool = True,
) -> list[ProcessedResume]:
    """
    Process one file or a folder of resumes.

    Speed strategy:
    1) Warm LLM / OCR models once.
    2) Parallelize text/OCR extraction across files.
    3) Run LLM sequentially on extracted text (shared GPU/CPU model).
    """
    root = Path(input_path)
    files = _collect_files(root)
    if not files:
        return []

    workers = max_workers or settings.max_workers
    if warmup:
        warmup_llm()

    # Stage 1: parallel text/OCR extraction (I/O + OCR heavy).
    extractions: dict[str, ExtractionResult | Exception] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(extract_resume_text, path): path for path in files}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extract text"):
            path = futures[fut]
            try:
                extractions[str(path)] = fut.result()
            except Exception as exc:  # noqa: BLE001
                extractions[str(path)] = exc

    # Stage 2: sequential LLM (one warm model; avoids GPU contention).
    results: list[ProcessedResume] = []
    for path in tqdm(files, desc="LLM extract"):
        started = time.perf_counter()
        key = str(path)
        payload = extractions.get(key)
        if isinstance(payload, Exception):
            results.append(
                ProcessedResume(
                    file=key,
                    extraction_method="",
                    char_count=0,
                    data={},
                    elapsed_sec=round(time.perf_counter() - started, 3),
                    error=str(payload),
                )
            )
            continue

        assert isinstance(payload, ExtractionResult)
        try:
            fields = extract_fields_with_phi4(payload.text)
            results.append(
                ProcessedResume(
                    file=key,
                    extraction_method=payload.method,
                    char_count=payload.char_count,
                    data=fields.model_dump(),
                    elapsed_sec=round(time.perf_counter() - started, 3),
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                ProcessedResume(
                    file=key,
                    extraction_method=payload.method,
                    char_count=payload.char_count,
                    data={},
                    elapsed_sec=round(time.perf_counter() - started, 3),
                    error=str(exc),
                )
            )

    if output_json:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        serializable = [asdict(item) for item in results]
        out.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")

    return results
