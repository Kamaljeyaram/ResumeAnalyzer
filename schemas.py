"""Pydantic schemas for structured resume JSON."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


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
