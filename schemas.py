"""Pydantic schemas for structured resume JSON."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

_EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,8}",
)
_GLUED_URL_RE = re.compile(
    r"(?i)(?<=[A-Za-z0-9])(https?://|www\.|github\.com|linkedin\.com|bit\.ly)",
)
_PHONE_DIGITS_RE = re.compile(r"\d+")


def clean_email(value: str) -> str:
    """Keep only the email; strip glued GitHub/LinkedIn/URLs from OCR."""
    raw = (value or "").strip()
    if not raw:
        return ""
    separated = _GLUED_URL_RE.sub(r" \1", raw)
    match = _EMAIL_RE.search(separated)
    if not match:
        return ""
    email = match.group(0).rstrip(".,;:)/]>")
    email = re.sub(r"(?i)(https?|www|github|linkedin).*$", "", email).rstrip(".")
    return email if "@" in email and "." in email.split("@")[-1] else ""


def clean_phone(value: str) -> str:
    """Normalize phone to digits with optional leading + (drop spaces/dashes)."""
    raw = (value or "").strip()
    if not raw:
        return ""
    raw = re.split(r"(?i)(https?://|www\.|@)", raw, maxsplit=1)[0]
    digits = "".join(_PHONE_DIGITS_RE.findall(raw))
    if len(digits) < 7:
        return ""
    has_plus = raw.lstrip().startswith("+")
    if has_plus or (
        len(digits) >= 11 and digits.startswith(("91", "1", "44", "61", "81"))
    ):
        return f"+{digits}"
    return digits


class ExperienceItem(BaseModel):
    title: str = ""
    company: str = ""
    duration: str = ""
    description: str = ""


class ResumeData(BaseModel):
    name: str = ""
    gmail: str = Field(default="", description="Email address (gmail or any email)")
    phn_no: str = Field(default="", description="Phone number")
    skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)

    @field_validator("gmail", mode="before")
    @classmethod
    def _normalize_gmail(cls, value: Any) -> str:
        return clean_email("" if value is None else str(value))

    @field_validator("phn_no", mode="before")
    @classmethod
    def _normalize_phone(cls, value: Any) -> str:
        return clean_phone("" if value is None else str(value))

    @field_validator("skills", mode="before")
    @classmethod
    def _normalize_skills(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            parts = [p.strip() for p in value.replace(";", ",").split(",")]
            return [p for p in parts if p]
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        return []

    @field_validator("experience", mode="before")
    @classmethod
    def _normalize_experience(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [{"description": text}] if text else []
        if isinstance(value, dict):
            return [value]
        return value

    @classmethod
    def empty(cls) -> "ResumeData":
        return cls()


RESUME_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "Full name of the candidate from the resume",
        },
        "gmail": {
            "type": "string",
            "description": "Email address found in the resume",
        },
        "phn_no": {
            "type": "string",
            "description": "Phone number found in the resume",
        },
        "skills": {
            "type": "array",
            "items": {"type": "string"},
            "description": "All skills and technologies listed in the resume",
        },
        "experience": {
            "type": "array",
            "description": "All jobs and internships from the resume",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Job or internship title"},
                    "company": {"type": "string", "description": "Employer or organization"},
                    "duration": {"type": "string", "description": "Employment dates"},
                    "description": {
                        "type": "string",
                        "description": "Short summary of responsibilities",
                    },
                },
                "required": ["title", "company", "duration", "description"],
            },
        },
    },
    "required": ["name", "gmail", "phn_no", "skills", "experience"],
}
