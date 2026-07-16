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
from schemas import ResumeData, clean_email, clean_phone

_model_lock = Lock()
_tokenizer = None
_model = None

_SOURCE_EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,8}",
)
_SOURCE_PHONE_RE = re.compile(
    r"(?:\+?\d[\d\s\-()]{8,}\d)",
)
_ALLCAPS_NAME_RE = re.compile(
    r"^\s*([A-Z][A-Z]+(?:[ \t]+[A-Z][A-Z]+){1,3})\s*$",
    re.MULTILINE,
)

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
DESC: <2-4 sentences covering role scope; name tools/products ONLY if written in this resume>

Rules:
- Use ONLY facts present in THIS resume text. Never invent a name, email, phone,
  company, skill, or product. If a field is missing, leave it blank after the colon
- EMAIL must be only the email address found in the text. Never invent one
- PHONE must be only the phone number found in the text (digits, optional leading +)
- NAME must match the candidate name written on the resume (often near the top or
  in a header/sidebar). Do not invent a different person
- Read EVERY page. Include skills from Skills / Tools / Technologies sections —
  list as many real tools as possible, separated by " | "
- JOB blocks = paid/real employment or internships ONLY (employer + role + dates)
- Experience often splits across pages: collect EVERY real job from ALL pages,
  even after a Projects block
- NEVER turn Projects / Academic Projects / Personal Projects / Hackathons /
  Coursework / Courses / Certifications / Training / Bootcamps into JOB blocks
- Titles with Course, Certification, Training, Participant, Workshop, Bootcamp
  are NOT jobs — skip them entirely (do not put them in SKILLS either)
- Online learning platforms (TryHackMe, TCM Security, Coursera, Udemy, etc.)
  are NOT employers unless the resume clearly lists a real internship/job there
- Numbered products/modules under one employer are NOT separate JOBS — mention
  them in DESC only if those names appear in this resume. Do not reuse example
  product names from these instructions
- DESC: summarize real responsibilities from this resume (2-4 sentences, ~400 chars).
  Name tools/platforms only when they appear in the text (e.g. Splunk, CrowdStrike).
  Do not dump every bullet verbatim
- SKILLS = tools/technologies only (Splunk, Python, EDR…). Never put course or
  certification exam names (e.g. Az-900, SC-200) in SKILLS
- COMPANY must be a real employer from the text, never "(Not specified)" / "N/A"
- One JOB block per distinct employer role
- If there are no real jobs/internships, omit JOB blocks entirely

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
    r"FREELANCE PROJECTS?|PROJECT DEPLOYMENTS?|"
    r"EDUCATION|ACHIEVEMENTS|CERTIFICATIONS|COURSES|PUBLICATIONS|"
    r"ADDITIONAL INFORMATION"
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

# Courses / certs / training mistaken for jobs (e.g. "SOC L1 Course Participant").
_COURSE_OR_CERT_TITLE = re.compile(
    r"(?i)\b("
    r"course|coursework|courses|certification|certificate|certified|"
    r"training|trainee|bootcamp|workshop|participant|learner|student|"
    r"mooc|nanodegree|specialization"
    r")\b",
)

_LEARNING_PLATFORM = re.compile(
    r"(?i)\b("
    r"tryhackme|hack\s*the\s*box|hackthebox|coursera|udemy|udacity|"
    r"pluralsight|linkedin\s*learning|skillshare|edx|tcm\s*security|"
    r"ine\.com|offensive\s*security|sans\s*institute|cybrary|"
    r"google\s*cloud\s*skills?\s*boost|aws\s*skill\s*builder"
    r")\b",
)

# Exam-style cert names that should not appear under skills.
_CERT_SKILL_RE = re.compile(
    r"(?i)^(?:"
    r"(?:az|sc|ms|ai|dp|pl|md|mb)-?\s*\d{2,4}\b.*"
    r"|comptia\s+\w+"
    r"|cissp|cism|ceh|oscp|ccna|ccnp|security\+"
    r")$",
)


_SKILL_HEADERS = {
    "SKILLS",
    "TECHNICAL SKILLS",
    "CORE COMPETENCIES",
    "COMPETENCIES",
    "EXPERTISE",
    "TECHNOLOGIES",
    "TOOLS",
    "TECHNICAL PROFICIENCIES",
}
_JOB_HEADERS = {
    "EXPERIENCE",
    "WORK EXPERIENCE",
    "PROFESSIONAL EXPERIENCE",
    "EMPLOYMENT",
    "WORK HISTORY",
    "INTERNSHIP",
    "INTERNSHIPS",
    "CAREER HISTORY",
}
_SUMMARY_HEADERS = {"SUMMARY", "PROFILE", "OBJECTIVE", "ABOUT"}
_SKIP_HEADERS = {
    "PROJECTS",
    "ACADEMIC PROJECTS",
    "PERSONAL PROJECTS",
    "KEY PROJECTS",
    "FREELANCE PROJECT",
    "FREELANCE PROJECTS",
    "PROJECT DEPLOYMENT",
    "PROJECT DEPLOYMENTS",
    "EDUCATION",
    "ACHIEVEMENTS",
    "CERTIFICATIONS",
    "COURSES",
    "PUBLICATIONS",
    "ADDITIONAL INFORMATION",
}

# Employer / internship lines that often appear on page 2 after Projects
# without repeating a "WORK EXPERIENCE" heading.
_JOB_LINE_RE = re.compile(
    r"(?ix)"
    r"^.{0,80}?"
    r"(?:"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s*[,/]?\s*\d{4}"
    r"|\d{1,2}[/-]\d{4}"
    r"|\d{4}"
    r")"
    r"\s*[-–—to]+\s*"
    r"(?:"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s*[,/]?\s*\d{4}"
    r"|\d{1,2}[/-]\d{4}"
    r"|\d{4}"
    r"|present|current|now|till\s+date"
    r")"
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


def _orphan_job_snippets(blocks: list[tuple[str, str]]) -> list[str]:
    """
    Recover job lines that sit after PROJECTS (often page-2 experience)
    when the resume does not repeat a Work Experience heading.
    """
    snippets: list[str] = []
    for header, body in blocks:
        # Only scan project-like sections — not education/certs.
        if not (
            "PROJECT" in header
            or header in {"FREELANCE PROJECT", "FREELANCE PROJECTS"}
        ):
            continue
        buf: list[str] = []
        for line in body.splitlines():
            stripped = line.strip()
            if not stripped:
                if buf and any(_JOB_LINE_RE.search(x) for x in buf):
                    # Prefer lines that look like employer rows, not year-only education.
                    chunk = "\n".join(buf)
                    if re.search(
                        r"(?i)\b(inc|llc|ltd|corp|company|solutions|technologies|"
                        r"systems|labs|pvt|private|intern|engineer|developer|"
                        r"manager|analyst|consultant)\b",
                        chunk,
                    ):
                        snippets.append(chunk)
                buf = []
                continue
            if re.match(
                r"(?i)^(tech\s*:|technologies\s*:|built\s+|developed\s+a\s+)",
                stripped,
            ):
                continue
            buf.append(stripped)
            if _JOB_LINE_RE.search(stripped) and len(stripped) < 140:
                if re.search(
                    r"(?i)\b(inc|llc|ltd|corp|company|solutions|technologies|"
                    r"systems|labs|pvt|private|intern|engineer|developer|"
                    r"manager|analyst|consultant)\b",
                    stripped,
                ):
                    snippets.append("\n".join(buf[-3:]))
                    buf = []
        if buf and any(_JOB_LINE_RE.search(x) for x in buf):
            chunk = "\n".join(buf)
            if re.search(
                r"(?i)\b(inc|llc|ltd|corp|company|solutions|technologies|"
                r"systems|labs|pvt|private|intern|engineer|developer|"
                r"manager|analyst|consultant)\b",
                chunk,
            ):
                snippets.append(chunk)
    return snippets


def _prepare_resume_text(text: str) -> str:
    """
    Prefer contact + skills + ALL experience sections for the LLM.

    Always reshape when section headers exist so Projects mid-resume does not
    hide Work Experience that continues on later pages.
    """
    text = text.strip()
    limit = settings.max_llm_chars
    blocks = _section_blocks(text)

    # Contact lines + any email/phone found anywhere (sidebar / mid-page layouts).
    first_section = _SECTION_START.search(text)
    if first_section:
        header = text[: first_section.start()].strip()
    else:
        header = "\n".join(text.splitlines()[:12]).strip()

    contact_bits: list[str] = []
    for email in _emails_in_text(text)[:2]:
        contact_bits.append(f"EMAIL: {email}")
    for phone in _phones_in_text(text)[:2]:
        contact_bits.append(f"PHONE: {phone}")
    guessed = _guess_name_from_text(text)
    if guessed:
        contact_bits.insert(0, f"NAME: {guessed}")
    if contact_bits:
        header = (header + "\n" + "\n".join(contact_bits)).strip()

    if not blocks:
        return text[:limit] if len(text) > limit else text

    parts: list[str] = [header] if header else []
    job_parts: list[str] = []
    skill_parts: list[str] = []
    summary_parts: list[str] = []

    for header_name, body in blocks:
        if header_name in _JOB_HEADERS:
            job_parts.append(f"{header_name}\n{body}")
        elif header_name in _SKILL_HEADERS:
            skill_parts.append(f"{header_name}\n{body}")
        elif header_name in _SUMMARY_HEADERS:
            summary_parts.append(f"{header_name}\n{body[:800]}")

    orphans = _orphan_job_snippets(blocks)
    if orphans:
        job_parts.append(
            "WORK EXPERIENCE (continued after projects / later pages)\n"
            + "\n".join(orphans)
        )

    # Put every experience block before skills fluff noise so the model sees
    # all roles even when Projects appeared between pages in the original.
    parts.extend(summary_parts)
    parts.extend(job_parts)
    parts.extend(skill_parts)

    if job_parts:
        parts.append(
            "NOTE: List a JOB block for every employer/internship above. "
            "Ignore standalone PROJECTS sections. Do not drop roles from later pages. "
            "Use NAME/EMAIL/PHONE from the contact lines when present. "
            "In DESC, only mention tools/products that appear in this resume text."
        )

    packed = "\n\n".join(p for p in parts if p).strip()
    if not packed:
        packed = text
    if len(packed) <= limit:
        return packed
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
    # Courses / certifications / training are never employment.
    if _COURSE_OR_CERT_TITLE.search(title):
        return False
    if _LEARNING_PLATFORM.search(company) and (
        _COURSE_OR_CERT_TITLE.search(title)
        or not description
        or _PLACEHOLDER.match(description)
    ):
        return False
    if _LEARNING_PLATFORM.search(f"{title} {company}"):
        # Platform name in title (e.g. "Tryhackme SOC Course") => not a job.
        if _COURSE_OR_CERT_TITLE.search(f"{title} {description}"):
            return False
    # College listed as company + project-like title => academic project, not a job.
    if _ACADEMIC_ORG.search(company) and _PROJECTISH_TITLE.search(title):
        return False
    if description and _PLACEHOLDER.match(description):
        return False
    return True


def _is_skill_not_cert(skill: str) -> bool:
    """Keep tools/tech; drop course and certification exam labels."""
    s = skill.strip()
    if not s:
        return False
    if _COURSE_OR_CERT_TITLE.search(s):
        return False
    if _CERT_SKILL_RE.match(s):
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
                if not _is_skill_not_cert(skill):
                    continue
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
        "gmail": clean_email(email),
        "phn_no": clean_phone(phone),
        "skills": skills,
        "experience": deduped,
    }


def _phones_in_text(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _SOURCE_PHONE_RE.finditer(text):
        cleaned = clean_phone(match.group(0))
        if len(cleaned) < 10:
            continue
        key = re.sub(r"\D", "", cleaned)
        if key in seen:
            continue
        seen.add(key)
        found.append(cleaned)
    return found


def _emails_in_text(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _SOURCE_EMAIL_RE.finditer(text):
        cleaned = clean_email(match.group(0))
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        found.append(cleaned)
    return found


def _guess_name_from_text(text: str) -> str:
    """Best-effort name when layout buries it (sidebars / mid-page headers)."""
    skip = {
        "SKILLS",
        "EXPERIENCE",
        "EDUCATION",
        "CERTIFICATIONS",
        "SUMMARY",
        "PROFESSIONAL",
        "HIGHLIGHTS",
        "INFORMATION",
        "SECURITY",
        "SOC ANALYST",
        "KEY HIGHLIGHTS",
        "WORK EXPERIENCE",
        "TECHNICAL SKILLS",
        "PAGE",
        "PROFESSIONAL SUMMARY",
    }
    for match in _ALLCAPS_NAME_RE.finditer(text):
        candidate = re.sub(r"[ \t]+", " ", match.group(1)).strip()
        if candidate in skip or len(candidate) < 5:
            continue
        words = candidate.split()
        if len(words) < 2 or len(words) > 4:
            continue
        if any(w in skip for w in words):
            continue
        if any(w in {"SIEM", "EDR", "AWS", "SQL", "IDS", "IPS", "DLP", "IBM"} for w in words):
            continue
        return candidate.title()
    return ""


def _name_grounded(name: str, source: str) -> bool:
    if not name.strip():
        return False
    source_fold = re.sub(r"[^a-z0-9]+", " ", source.lower())
    tokens = [t for t in re.findall(r"[a-zA-Z]+", name) if len(t) > 1]
    if len(tokens) < 2:
        return False
    return all(t.lower() in source_fold for t in tokens)


def _ground_parsed_fields(parsed: dict[str, Any], source: str) -> dict[str, Any]:
    """Override invented contact fields using regex hits from the resume text."""
    emails = _emails_in_text(source)
    phones = _phones_in_text(source)
    source_l = source.lower()

    email = parsed.get("gmail") or ""
    if email and email.lower() not in source_l:
        email = emails[0] if emails else ""
    elif not email and emails:
        email = emails[0]

    phone = parsed.get("phn_no") or ""
    phone_digits = re.sub(r"\D", "", phone)
    source_digits = re.sub(r"\D", "", source)
    if phone and phone_digits and phone_digits not in source_digits:
        phone = phones[0] if phones else ""
    elif not phone and phones:
        phone = phones[0]

    name = parsed.get("name") or ""
    if not _name_grounded(name, source):
        guessed = _guess_name_from_text(source)
        if guessed:
            name = guessed

    # Drop product/tool name-drops that are not in this resume (prompt leakage).
    experience = []
    for job in parsed.get("experience") or []:
        item = dict(job)
        desc = item.get("description") or ""

        def _keep_product_clause(clause: str) -> bool:
            tokens = re.findall(r"[A-Za-z][A-Za-z0-9+.#-]{2,}", clause)
            meaningful = [
                t
                for t in tokens
                if t.lower()
                not in {
                    "key",
                    "products",
                    "include",
                    "modules",
                    "and",
                    "with",
                    "the",
                    "for",
                }
            ]
            if not meaningful:
                return True
            return any(t.lower() in source_l for t in meaningful)

        parts = re.split(r"(?<=[.!?])\s+", desc)
        kept = [p for p in parts if _keep_product_clause(p)]
        item["description"] = " ".join(kept).strip()
        experience.append(item)

    grounded_skills: list[str] = []
    seen_skills: set[str] = set()

    def _add_skill(s: str) -> None:
        s = s.strip(" -•\t,;")
        if not s or len(s) < 2 or len(s) > 60:
            return
        key = s.lower()
        if key in seen_skills:
            return
        seen_skills.add(key)
        grounded_skills.append(s)

    for skill in parsed.get("skills") or []:
        s = str(skill).strip()
        if not s or not _is_skill_not_cert(s):
            continue
        if s.lower() in source_l:
            _add_skill(s)
            continue
        tokens = [t for t in re.findall(r"[a-z0-9+#.]{3,}", s.lower())]
        if tokens and all(t in source_l for t in tokens):
            _add_skill(s)

    # Pull tools from common resume "Category- Tool" / comma lists when LLM undersampled.
    for match in re.finditer(
        r"(?im)^(?:SIEM|EDR|Firewall|Email\s*Gateway|Web\s*Proxy|Web\s*Application\s*Firewall|"
        r"Anti-?Malware|IDS/?IPS|Ticketing\s*Tools|Malware\s*Analysis|Threat\s*intelligence|"
        r"Vulnerability\s*Management)\s*[-–:]\s*(.+)$",
        source,
    ):
        for part in re.split(r"\s*,\s*|\s*&\s*|\s*/\s*", match.group(1)):
            _add_skill(part)

    parsed = {
        **parsed,
        "name": name,
        "gmail": clean_email(email),
        "phn_no": clean_phone(phone),
        "skills": grounded_skills,
        "experience": experience,
    }
    return parsed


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
        raw = _chat_ollama(user_content, num_predict=1200)
    else:
        raw = _chat_transformers(user_content, max_new_tokens=1200)

    parsed = _parse_labeled_response(raw)
    grounded = _ground_parsed_fields(parsed, resume_text)
    return ResumeData.model_validate(grounded)
