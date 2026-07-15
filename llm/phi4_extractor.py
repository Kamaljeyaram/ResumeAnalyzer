"""Structured resume field extraction via Ollama (default) or Hugging Face transformers.

Flow:
  extracted resume text
    -> LLM analyzes and replies in a fixed labeled format
    -> Python parser converts that into ResumeData / JSON
"""

from __future__ import annotations

import re
from threading import Lock
from typing import Any

from config import settings
from schemas import ResumeData

_model_lock = Lock()
_tokenizer = None
_model = None

SYSTEM_PROMPT = (
    "You analyze full multi-page resumes. "
    "Reply in the exact labeled format the user asks for. "
    "Copy facts from the resume only. Do not invent values. "
    "Do not use JSON or markdown."
)

USER_PROMPT = """Analyze this FULL resume (all pages combined) and fill the template.

Reply with EXACTLY this format (no extra commentary):

NAME: <full name>
EMAIL: <email address>
PHONE: <phone number>
SKILLS: <skill1> | <skill2> | <skill3>
JOB:
TITLE: <job or internship title>
COMPANY: <employer / company name>
DURATION: <start - end dates>
DESC: <one short sentence>

Rules:
- Read EVERY page. Include skills from the whole resume Skills / Technical Skills /
  Tools / Technologies sections — list as many real tools as possible, separated by " | "
- JOB blocks = real employment or internships ONLY (employer + role + dates)
- NEVER turn Projects / Academic Projects / Personal Projects / Hackathons /
  Coursework / Certifications into JOB blocks
- If a section is titled PROJECTS (or similar), ignore it for JOB
- COMPANY must be a real employer (company), not a college for a project, and never
  "(Not specified)" / "N/A" / "None"
- One JOB block per distinct employer role (do not split bullets into multiple JOBS)
- If there are no real jobs/internships, omit JOB blocks entirely
- Keep DESC to one short sentence

FULL RESUME TEXT:
{resume_text}
"""

_FIELD_RE = re.compile(
    r"^(NAME|EMAIL|PHONE|SKILLS|TITLE|COMPANY|DURATION|DESC)\s*:\s*(.*)$",
    re.IGNORECASE,
)

_SECTION_START = re.compile(
    r"^(?P<header>"
    r"SUMMARY|PROFILE|OBJECTIVE|ABOUT|"
    r"SKILLS|TECHNICAL SKILLS|CORE COMPETENCIES|COMPETENCIES|EXPERTISE|"
    r"TECHNOLOGIES|TOOLS|TECHNICAL PROFICIENCIES|"
    r"EXPERIENCE|WORK EXPERIENCE|PROFESSIONAL EXPERIENCE|EMPLOYMENT|"
    r"WORK HISTORY|INTERNSHIP|INTERNSHIPS|CAREER HISTORY|"
    r"PROJECTS|ACADEMIC PROJECTS|PERSONAL PROJECTS|KEY PROJECTS|"
    r"EDUCATION|ACHIEVEMENTS|CERTIFICATIONS|COURSES|PUBLICATIONS"
    r")(?:\s*\([^)]*\))?\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_PLACEHOLDER = re.compile(
    r"^(?:n/?a|none|null|unknown|not specified|\(not specified\)|-|—|–|\.)\s*$",
    re.IGNORECASE,
)

_ACADEMIC_ORG = re.compile(
    r"\b(university|college|institute|school|polytechnic|academy)\b",
    re.IGNORECASE,
)

_PROJECTISH_TITLE = re.compile(
    r"\b(system|project|application|portal|platform|website|app|lab|simulation|"
    r"detection system|monitoring system)\b",
    re.IGNORECASE,
)


def _section_blocks(text: str) -> list[tuple[str, str]]:
    """Split combined multi-page text into (header, body) sections."""
    matches = list(_SECTION_START.finditer(text))
    if not matches:
        return []
    blocks: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        header = match.group("header").upper()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            blocks.append((header, body))
    return blocks


def _prepare_resume_text(text: str) -> str:
    """
    Send full multi-page resume when possible.

    If over the limit, keep contact header + ALL skills sections + ALL
    experience/internship sections from every page (skip projects/education fluff).
    """
    text = text.strip()
    limit = settings.max_llm_chars
    if len(text) <= limit:
        return text

    lines = text.splitlines()
    header = "\n".join(lines[:12]).strip()
    blocks = _section_blocks(text)

    skill_headers = {
        "SKILLS",
        "TECHNICAL SKILLS",
        "CORE COMPETENCIES",
        "COMPETENCIES",
        "EXPERTISE",
        "TECHNOLOGIES",
        "TOOLS",
        "TECHNICAL PROFICIENCIES",
    }
    job_headers = {
        "EXPERIENCE",
        "WORK EXPERIENCE",
        "PROFESSIONAL EXPERIENCE",
        "EMPLOYMENT",
        "WORK HISTORY",
        "INTERNSHIP",
        "INTERNSHIPS",
        "CAREER HISTORY",
    }

    parts = [header]
    for header_name, body in blocks:
        if header_name in skill_headers or header_name in job_headers:
            parts.append(f"{header_name}\n{body}")
        elif header_name in {"SUMMARY", "PROFILE", "OBJECTIVE", "ABOUT"}:
            parts.append(f"{header_name}\n{body[:800]}")

    packed = "\n\n".join(p for p in parts if p).strip()
    if len(packed) <= limit:
        return packed
    # Prefer skills + jobs over older header truncation.
    return packed[:limit]


def _split_skills(value: str) -> list[str]:
    if not value.strip():
        return []
    parts = re.split(r"\s*\|\s*|\s*;\s*", value)
    # Also split plain commas when not looking like "Office 365" alone is fine;
    # keep comma split for long skill dumps.
    if len(parts) == 1 and "," in value:
        parts = re.split(r"\s*,\s*", value)
    skills: list[str] = []
    seen: set[str] = set()
    for part in parts:
        skill = part.strip(" -•\t")
        if not skill or len(skill) < 2 or len(skill) > 60:
            continue
        key = skill.lower()
        if key in seen:
            continue
        seen.add(key)
        skills.append(skill)
    return skills


def _is_real_job(title: str, company: str, duration: str, description: str) -> bool:
    if not title or not company or not duration:
        return False
    if _PLACEHOLDER.match(company) or _PLACEHOLDER.match(duration) or _PLACEHOLDER.match(title):
        return False
    # College listed as company + project-like title => academic project, not a job.
    if _ACADEMIC_ORG.search(company) and _PROJECTISH_TITLE.search(title):
        return False
    if description and _PLACEHOLDER.match(description):
        return False
    return True


def _parse_labeled_response(text: str) -> dict[str, Any]:
    """Parse the LLM's labeled text format into a resume dict."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines)

    name = ""
    email = ""
    phone = ""
    skills: list[str] = []
    experience: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    def flush_job() -> None:
        nonlocal current
        if not current:
            return
        title = current.get("title", "").strip()
        company = current.get("company", "").strip()
        duration = current.get("duration", "").strip()
        description = current.get("description", "").strip()
        if _is_real_job(title, company, duration, description):
            # Models sometimes append project notes into DESC — drop that tail.
            description = re.split(
                r"\bPROJECTS?\b\s*:|\bWORK EXPERIENCE\b\s*:",
                description,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            description = re.sub(
                r"\(Note:.*?\)\s*$",
                "",
                description,
                flags=re.IGNORECASE,
            ).strip()
            experience.append(
                {
                    "title": title,
                    "company": company,
                    "duration": duration,
                    "description": description,
                }
            )
        current = None

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if re.match(r"^JOB\s*:?\s*$", line, re.IGNORECASE):
            flush_job()
            current = {
                "title": "",
                "company": "",
                "duration": "",
                "description": "",
            }
            continue

        match = _FIELD_RE.match(line)
        if not match:
            if current is not None and current.get("description"):
                current["description"] = f"{current['description']} {line}".strip()
            continue

        key = match.group(1).upper()
        value = match.group(2).strip()

        if key == "NAME":
            name = value
        elif key == "EMAIL":
            email = value
        elif key == "PHONE":
            phone = value
        elif key == "SKILLS":
            for skill in _split_skills(value):
                if skill.lower() not in {s.lower() for s in skills}:
                    skills.append(skill)
        elif key in {"TITLE", "COMPANY", "DURATION", "DESC"}:
            if current is None:
                current = {
                    "title": "",
                    "company": "",
                    "duration": "",
                    "description": "",
                }
            field_map = {
                "TITLE": "title",
                "COMPANY": "company",
                "DURATION": "duration",
                "DESC": "description",
            }
            current[field_map[key]] = value

    flush_job()

    # Deduplicate near-identical JOB blocks (same title+company+duration).
    deduped: list[dict[str, str]] = []
    seen_jobs: set[tuple[str, str, str]] = set()
    for job in experience:
        key = (
            job["title"].lower(),
            job["company"].lower(),
            job["duration"].lower(),
        )
        if key in seen_jobs:
            continue
        seen_jobs.add(key)
        deduped.append(job)

    return {
        "name": name,
        "gmail": email,
        "phn_no": phone,
        "skills": skills,
        "experience": deduped,
    }


def _resolve_device() -> str:
    if settings.device != "auto":
        return settings.device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def _load_transformers():
    global _tokenizer, _model
    if _model is not None and _tokenizer is not None:
        return _tokenizer, _model

    with _model_lock:
        if _model is not None and _tokenizer is not None:
            return _tokenizer, _model

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        device = _resolve_device()
        model_path = settings.resolved_model_path()
        print(f"Loading model from: {model_path} (device={device})")
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        use_4bit = settings.load_in_4bit and device == "cuda"
        load_kwargs: dict[str, Any] = {
            "device_map": "auto" if device == "cuda" else None,
        }

        if use_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            load_kwargs["torch_dtype"] = torch.float16
        else:
            load_kwargs["torch_dtype"] = (
                torch.float16 if device == "cuda" else torch.float32
            )

        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        if device == "cpu":
            model = model.to(device)
        model.eval()

        _tokenizer = tokenizer
        _model = model
        return _tokenizer, _model


def _chat_transformers(user_content: str, max_new_tokens: int = 640) -> str:
    import torch

    tokenizer, model = _load_transformers()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output_ids[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def _chat_ollama(user_content: str, *, num_predict: int = 640) -> str:
    import json as _json
    import urllib.error
    import urllib.request

    # No JSON schema forcing — model replies in labeled text; we parse it.
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "num_predict": num_predict,
            "num_ctx": 8192,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    req = urllib.request.Request(
        url,
        data=_json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = _json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {settings.ollama_base_url}. "
            f"Start it (ollama serve) and pull the model: "
            f"ollama pull {settings.ollama_model}"
        ) from exc
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama error ({exc.code}) for model '{settings.ollama_model}': {detail}. "
            f"If the model is missing, run: ollama pull {settings.ollama_model}"
        ) from exc
    return body.get("message", {}).get("content", "")


def _warmup_ollama() -> None:
    import json as _json
    import urllib.error
    import urllib.request

    tags_url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=10) as resp:
            body = _json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {settings.ollama_base_url}. "
            f"Install/start Ollama, then run: ollama pull {settings.ollama_model}"
        ) from exc

    names = {m.get("name", "") for m in body.get("models", [])}
    model = settings.ollama_model
    if not any(name == model or name.startswith(model) for name in names):
        available = ", ".join(sorted(names)) or "(none)"
        raise RuntimeError(
            f"Ollama model '{model}' not found (have: {available}). "
            f"Run: ollama pull {model}"
        )

    _chat_ollama(
        "Reply with only:\nNAME:\nEMAIL:\nPHONE:\nSKILLS:\n",
        num_predict=48,
    )
    print(f"Ollama ready: {model} @ {settings.ollama_base_url} (GPU warm)")


def warmup_llm() -> None:
    if settings.llm_backend == "ollama":
        _warmup_ollama()
    elif settings.llm_backend == "transformers":
        _load_transformers()


def extract_fields_with_phi4(resume_text: str) -> ResumeData:
    """LLM analyzes resume in labeled text; Python parses into structured data."""
    if not resume_text.strip():
        return ResumeData.empty()

    user_content = USER_PROMPT.format(resume_text=_prepare_resume_text(resume_text))
    if settings.llm_backend == "ollama":
        raw = _chat_ollama(user_content, num_predict=900)
    else:
        raw = _chat_transformers(user_content, max_new_tokens=900)

    parsed = _parse_labeled_response(raw)
    return ResumeData.model_validate(parsed)
