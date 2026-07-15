"""Download the configured Hugging Face model onto the D: drive.

Tips for slow HF downloads (common from India / some ISPs):
  1. Faster multipart downloader (recommended):
       pip install -U huggingface_hub hf_transfer
       then re-run this script (HF_HUB_ENABLE_HF_TRANSFER=1 is set below).

  2. Or skip HF entirely and use Ollama (often much faster):
       winget install Ollama.Ollama
       ollama pull llama3.2:1b
       $env:LLM_BACKEND="ollama"
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download

from config import settings

# Multipart Rust downloader — large speedup when hf_transfer is installed.
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def main() -> None:
    target = Path(settings.local_model_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"HF cache : {settings.hf_home}")
    print(f"Repo     : {settings.model_id}")
    print(f"Saving to: {target}")
    print(
        "Note: Llama models are gated. Accept the license at\n"
        "  https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct\n"
        "then run:  huggingface-cli login"
    )

    try:
        import hf_transfer  # noqa: F401

        print("Using hf_transfer (fast multipart download).")
    except ImportError:
        print(
            "WARNING: hf_transfer not installed — downloads will be slow.\n"
            "  Fix:  pip install -U hf_transfer\n"
            "  Or use Ollama instead (see docstring at top of this file)."
        )

    path = snapshot_download(
        repo_id=settings.model_id,
        local_dir=str(target),
        allow_patterns=[
            "*.json",
            "*.md",
            "*.txt",
            "LICENSE*",
            "NOTICE*",
            ".gitattributes",
            "*.safetensors",
            "*.model",
        ],
        max_workers=8,
    )
    shards = sorted(Path(path).glob("model*.safetensors"))
    print(f"Done: {path}")
    print(f"Weight files ({len(shards)}):")
    for shard in shards:
        print(f"  - {shard.name} ({shard.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
