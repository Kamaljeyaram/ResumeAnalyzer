"""CLI for fast resume data extraction."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pipeline import process_one, process_resumes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract name, gmail, phone, skills, and experience from resumes "
            "using PyMuPDF / PaddleOCR + Ollama (llama3.2:3b)."
        )
    )
    parser.add_argument(
        "input",
        help="Path to a resume file or a directory of resumes",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output/results.json",
        help="Where to write the JSON results (default: output/results.json)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel workers for text/OCR extraction",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip LLM warmup before processing",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = Path(args.input)

    if input_path.is_file():
        result = process_one(input_path)
        payload = [asdict(result)]
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    results = process_resumes(
        input_path,
        output_json=args.output,
        max_workers=args.workers,
        warmup=not args.no_warmup,
    )
    print(f"Processed {len(results)} resume(s) -> {args.output}")
    errors = [r for r in results if r.error]
    if errors:
        print(f"Failures: {len(errors)}")
        for item in errors:
            print(f"  - {item.file}: {item.error}")


if __name__ == "__main__":
    main()
