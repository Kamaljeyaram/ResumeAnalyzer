"""Runtime configuration for the resume extraction pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Minimum extractable characters before treating a PDF as scanned.
    min_text_chars: int = int(os.getenv("MIN_TEXT_CHARS", "80"))

    # Max chars sent to LLM. Higher so multi-page resumes keep skills + jobs.
    max_llm_chars: int = int(os.getenv("MAX_LLM_CHARS", "9000"))

    # Parallel workers for file I/O / OCR routing (LLM stays single-threaded).
    max_workers: int = int(os.getenv("MAX_WORKERS", "4"))

    # Default backend is Ollama (no Hugging Face download).
    # Set LLM_BACKEND=transformers to use a local HF model instead.
    llm_backend: str = os.getenv("LLM_BACKEND", "ollama")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "phi4-mini")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

    # Optional Hugging Face / transformers path (only used when LLM_BACKEND=transformers).
    model_id: str = os.getenv(
        "MODEL_ID",
        os.getenv("PHI4_MODEL_ID", "meta-llama/Llama-3.2-1B-Instruct"),
    )
    local_model_dir: str = os.getenv(
        "MODEL_LOCAL_DIR", r"D:\models\Llama-3.2-1B-Instruct"
    )
    hf_home: str = os.getenv("HF_HOME", r"D:\hf-cache")

    # Device / precision for transformers backend.
    device: str = os.getenv("DEVICE", "auto")  # auto | cpu | cuda
    load_in_4bit: bool = os.getenv("LOAD_IN_4BIT", "0") == "1"

    # PaddleOCR language / device.
    ocr_lang: str = os.getenv("OCR_LANG", "en")
    ocr_use_gpu: bool = os.getenv("OCR_USE_GPU", "0") == "1"
    # OCR backend: tesseract (default, fast) | paddle | auto (tesseract then paddle)
    ocr_engine: str = os.getenv("OCR_ENGINE", "tesseract").strip().lower()
    tesseract_lang: str = os.getenv("TESSERACT_LANG", "eng")
    tesseract_cmd: str = os.getenv("TESSERACT_CMD", "")

    def resolved_model_path(self) -> str:
        """Use local HF copy only when weight files are present."""
        local = Path(self.local_model_dir)
        if not (local / "config.json").exists():
            return self.model_id
        sharded = list(local.glob("model-*-of-*.safetensors"))
        single = (local / "model.safetensors").exists()
        if sharded or single:
            return str(local)
        return self.model_id


settings = Settings()

# HF cache dirs only matter for the transformers backend.
if settings.llm_backend == "transformers":
    hf_home = Path(settings.hf_home)
    hf_home.mkdir(parents=True, exist_ok=True)
    Path(settings.local_model_dir).parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))
