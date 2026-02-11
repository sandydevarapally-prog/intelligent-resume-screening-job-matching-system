"""Job description processing and feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ROLE_KEYWORDS, SKILL_LEXICON, SKILL_NORMALIZATION_MAP
from .utils import safe_lower, unique_preserve_order

JD_YEARS_PATTERN = re.compile(
    r"(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)",
    re.IGNORECASE,
)


@dataclass
class ParsedJobDescription:
    job_id: str
    title: str
    raw_text: str
    cleaned_text: str
    required_skills: list[str]
    role_keywords: list[str]
    required_years_experience: float | None


class JobDescriptionProcessor:
    """Extract required fields from JD text for matching."""

    def __init__(self, preprocessor) -> None:
        self.preprocessor = preprocessor

    def parse(self, job_id: str, title: str, text: str) -> ParsedJobDescription:
        prep = self.preprocessor.preprocess(text)
        cleaned_text = str(prep["filtered_text"])

        required_skills = self.extract_required_skills(text)
        role_keywords = self.extract_role_keywords(text)
        required_years = self.extract_required_experience(text)

        return ParsedJobDescription(
            job_id=job_id,
            title=title,
            raw_text=text,
            cleaned_text=cleaned_text,
            required_skills=required_skills,
            role_keywords=role_keywords,
            required_years_experience=required_years,
        )

    @staticmethod
    def extract_required_skills(text: str) -> list[str]:
        lower = safe_lower(text)
        skills = [skill for skill in SKILL_LEXICON if safe_lower(skill) in lower]
        canonical = [
            SKILL_NORMALIZATION_MAP.get(safe_lower(skill), skill.title() if skill.islower() else skill)
            for skill in skills
        ]
        return unique_preserve_order(canonical)

    @staticmethod
    def extract_role_keywords(text: str) -> list[str]:
        lower = safe_lower(text)
        roles = [role for role in ROLE_KEYWORDS if role in lower]
        return unique_preserve_order([role.title() for role in roles])

    @staticmethod
    def extract_required_experience(text: str) -> float | None:
        match = JD_YEARS_PATTERN.search(text)
        if not match:
            return None
        return float(match.group(1))

    @staticmethod
    def vectorize_job_descriptions(jd_texts: list[str], max_features: int = 2000) -> tuple[TfidfVectorizer, Any]:
        """Convert job descriptions to TF-IDF vectors for baseline matching."""
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(jd_texts)
        return vectorizer, matrix
