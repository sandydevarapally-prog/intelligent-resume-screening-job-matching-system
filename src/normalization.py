"""Data normalization utilities for parsed resume fields."""

from __future__ import annotations

from datetime import datetime
from dateutil import parser as date_parser
import re
from typing import Any

import pandas as pd

from .config import EDUCATION_MAP, SKILL_NORMALIZATION_MAP
from .utils import current_year, safe_lower, unique_preserve_order


def normalize_skill_name(skill: str) -> str:
    key = safe_lower(skill)
    return SKILL_NORMALIZATION_MAP.get(key, skill.strip().title())


def normalize_skills(skills: list[str]) -> list[str]:
    return unique_preserve_order([normalize_skill_name(skill) for skill in skills if skill.strip()])


def normalize_degree_label(degree_text: str) -> str:
    normalized = safe_lower(degree_text)
    for raw, canonical in EDUCATION_MAP.items():
        if raw in normalized:
            return canonical
    return degree_text.strip().title()


def _parse_partial_date(text: str) -> datetime | None:
    """Parse month-year/year strings and handle 'present/current'."""
    txt = safe_lower(text)
    if not txt:
        return None
    if txt in {"present", "current", "now", "till date"}:
        return datetime.today()

    txt = re.sub(r"[^a-z0-9\s]", " ", txt)

    try:
        return date_parser.parse(txt, default=datetime(current_year(), 1, 1), fuzzy=True)
    except (ValueError, OverflowError):
        return None


def calculate_experience_years(experience_records: list[dict[str, Any]]) -> float:
    """
    Compute cumulative experience duration in years from extracted date ranges.
    Overlaps are approximated by month-level union.
    """
    covered_months: set[tuple[int, int]] = set()

    for rec in experience_records:
        start = _parse_partial_date(str(rec.get("start", "")))
        end = _parse_partial_date(str(rec.get("end", "")))

        if not start or not end or end < start:
            continue

        year = start.year
        month = start.month
        while (year < end.year) or (year == end.year and month <= end.month):
            covered_months.add((year, month))
            month += 1
            if month > 12:
                month = 1
                year += 1

    years = len(covered_months) / 12.0
    return round(years, 2)


def normalize_education(education_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in education_records:
        out.append(
            {
                **rec,
                "degree": normalize_degree_label(str(rec.get("degree", "Unknown"))),
            }
        )
    return out


def parsed_records_to_dataframes(parsed_items: list[dict[str, Any]]) -> dict[str, pd.DataFrame]:
    """Flatten parsed nested data into tabular DataFrames."""
    candidate_rows: list[dict[str, Any]] = []
    skill_rows: list[dict[str, Any]] = []
    edu_rows: list[dict[str, Any]] = []
    exp_rows: list[dict[str, Any]] = []

    for item in parsed_items:
        candidate_id = item["candidate_id"]
        candidate_rows.append(
            {
                "candidate_id": candidate_id,
                "years_experience": item.get("years_experience", 0.0),
                "resume_text": item.get("resume_text", ""),
            }
        )

        for skill in item.get("skills", []):
            skill_rows.append({"candidate_id": candidate_id, "skill": skill})

        for edu in item.get("education", []):
            edu_rows.append({"candidate_id": candidate_id, **edu})

        for exp in item.get("experience", []):
            exp_rows.append({"candidate_id": candidate_id, **exp})

    return {
        "candidates": pd.DataFrame(candidate_rows),
        "skills": pd.DataFrame(skill_rows),
        "education": pd.DataFrame(edu_rows),
        "experience": pd.DataFrame(exp_rows),
    }
