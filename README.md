# Resume Analyzer

Fast resume data extraction pipeline:

1. **PyMuPDF** — text from digital PDFs  
2. **python-docx** — text from Word (`.docx`) resumes  
3. **PaddleOCR** — OCR fallback for scanned PDFs / images  
4. **Ollama (`llama3.2:3b`)** — structured JSON (`name`, `gmail`, `phn_no`, `skills`, `experience`)

## Speed strategy

| Step | Approach |
|------|----------|
| Text vs OCR | Prefer native text; OCR only when char count is below threshold |
| Model loading | Warm singleton OCR + LLM (load once, reuse) |
| Batch files | Parallel text/OCR extraction, then sequential LLM (avoids GPU thrash) |
| Prompt size | Truncate long resumes before inference (`MAX_LLM_CHARS`) |
| Model | Default **Ollama llama3.2:3b** (no Hugging Face download) |

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Ollama (default LLM)

1. Install Ollama: https://ollama.com/download  
2. Pull the model:

```powershell
ollama pull llama3.2:3b
```

That is enough — `LLM_BACKEND` already defaults to `ollama`.

### PaddlePaddle on Windows / GPU

- CPU: `pip install paddlepaddle` (see [Paddle install guide](https://www.paddlepaddle.org.cn/install/quick))
- GPU OCR: set `OCR_USE_GPU=1` after installing a CUDA-matching Paddle wheel

### Optional: Hugging Face transformers backend

Only if you prefer a local HF model instead of Ollama:

```powershell
$env:LLM_BACKEND="transformers"
$env:DEVICE="cuda"
huggingface-cli login
python download_model.py
```

## Usage

```bash
# Single resume
python main.py path\to\resume.pdf -o output\result.json

# Folder of resumes
python main.py path\to\resumes -o output\results.json --workers 4
```

### Example output

```json
[
  {
    "file": "resumes/jane.pdf",
    "extraction_method": "native",
    "char_count": 4120,
    "data": {
      "name": "Jane Doe",
      "gmail": "jane.doe@gmail.com",
      "phn_no": "+1 555-0100",
      "skills": ["Python", "SQL", "AWS"],
      "experience": [
        {
          "title": "Software Engineer",
          "company": "Acme Corp",
          "duration": "2021 - Present",
          "description": "Built APIs and data pipelines."
        }
      ]
    },
    "elapsed_sec": 2.41,
    "error": null
  }
]
```

## Environment knobs

| Variable | Default | Meaning |
|----------|---------|---------|
| `LLM_BACKEND` | `ollama` | `ollama` or `transformers` |
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model tag |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama API base URL |
| `MIN_TEXT_CHARS` | `80` | Below this → treat as scanned / run OCR |
| `MAX_LLM_CHARS` | `6000` | Resume chars sent to the LLM |
| `MAX_WORKERS` | `4` | Parallel text/OCR workers |
| `MODEL_ID` | `meta-llama/Llama-3.2-1B-Instruct` | HF repo id (transformers only) |
| `MODEL_LOCAL_DIR` | `D:\models\Llama-3.2-1B-Instruct` | Local model folder (transformers only) |
| `HF_HOME` | `D:\hf-cache` | Hugging Face cache root (transformers only) |
| `DEVICE` | `auto` | `auto` / `cpu` / `cuda` (transformers only) |
| `LOAD_IN_4BIT` | `0` | Optional 4-bit (transformers only) |
| `OCR_LANG` | `en` | PaddleOCR language |
| `OCR_USE_GPU` | `0` | Use GPU for OCR |

## Project layout

```
resume_analyzer/
  config.py
  main.py
  pipeline.py
  schemas.py
  extractors/
    text_extractor.py
    ocr_extractor.py
    router.py
  llm/
    phi4_extractor.py
```
