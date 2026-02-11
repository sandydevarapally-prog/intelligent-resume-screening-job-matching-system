"""Resume parsing and entity extraction (skills, education, experience)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from spacy.matcher import PhraseMatcher

from .config import EDUCATION_MAP, SKILL_LEXICON, SKILL_NORMALIZATION_MAP
from .utils import clean_whitespace, safe_lower, unique_preserve_order

MONTH_PATTERN = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DATE_RANGE_PATTERN = re.compile(
    rf"((?:{MONTH_PATTERN}\s+)?(?:19\d{{2}}|20\d{{2}}))\s*(?:-|to)\s*((?:{MONTH_PATTERN}\s+)?(?:19\d{{2}}|20\d{{2}}|present|current))",
    re.IGNORECASE,
)

YEARS_EXPERIENCE_PATTERN = re.compile(r"(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience", re.IGNORECASE)

EDU_PATTERN = re.compile(
    r"(bachelor(?:'s)?|b\.tech|b\.e|bs|b\.sc|master(?:'s)?|m\.tech|m\.e|ms|mba|phd|doctorate)",
    re.IGNORECASE,
)


@dataclass
class ParsedResume:
    candidate_id: str
    skills_raw: list[str]
    skills_normalized: list[str]
    education: list[dict[str, Any]]
    experience: list[dict[str, Any]]
    explicit_years_experience: float | None


class ResumeParser:
    """Parses structured entities from preprocessed resume text."""

    def __init__(self, nlp) -> None:
        self.nlp = nlp
        self.skill_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        patterns = [self.nlp.make_doc(skill) for skill in SKILL_LEXICON]
        self.skill_matcher.add("SKILL", patterns)

    def parse_resume(self, candidate_id: str, raw_text: str, preprocessed_text: str) -> ParsedResume:
        doc = self.nlp(raw_text)
        cleaned_doc = self.nlp(preprocessed_text)

        skills_raw = self.extract_skills(raw_text, cleaned_doc)
        skills_normalized = self.normalize_skills(skills_raw)
        education = self.extract_education(raw_text, doc)
        experience = self.extract_experience(raw_text, doc)
        explicit_years = self.extract_explicit_years_experience(raw_text)

        return ParsedResume(
            candidate_id=candidate_id,
            skills_raw=skills_raw,
            skills_normalized=skills_normalized,
            education=education,
            experience=experience,
            explicit_years_experience=explicit_years,
        )

    def extract_skills(self, raw_text: str, doc) -> list[str]:
        """
        Hybrid skill extraction:
        1) Lexicon keyword checks
        2) spaCy PhraseMatcher for multi-token skills
        3) NER-assisted capture for PRODUCT/ORG mentions that map to known skills
        """
        lower_text = safe_lower(raw_text)
        found: list[str] = []

        for term in SKILL_LEXICON:
            if term.lower() in lower_text:
                found.append(term)

        for _, start, end in self.skill_matcher(doc):
            found.append(doc[start:end].text)

        for ent in doc.ents:
            if ent.label_ in {"PRODUCT", "ORG", "LANGUAGE"}:
                candidate = ent.text.strip()
                if safe_lower(candidate) in SKILL_NORMALIZATION_MAP:
                    found.append(candidate)

        return unique_preserve_order([clean_whitespace(skill) for skill in found if skill.strip()])

    @staticmethod
    def normalize_skills(skills: list[str]) -> list[str]:
        normalized: list[str] = []
        for skill in skills:
            key = safe_lower(skill)
            normalized.append(SKILL_NORMALIZATION_MAP.get(key, skill.strip().title()))
        return unique_preserve_order(normalized)

    @staticmethod
    def extract_education(raw_text: str, doc) -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

        org_candidates = [ent.text for ent in doc.ents if ent.label_ == "ORG"]

        for line in lines:
            match = EDU_PATTERN.search(line)
            if not match:
                continue

            degree_key = safe_lower(match.group(1))
            degree = EDUCATION_MAP.get(degree_key, match.group(1).title())

            institution = ""
            for org in org_candidates:
                if org.lower() in line.lower():
                    institution = org
                    break

            results.append(
                {
                    "degree": degree,
                    "institution": institution or "Unknown",
                    "source_line": line,
                }
            )

        return results

    @staticmethod
    def extract_experience(raw_text: str, doc) -> list[dict[str, str]]:
        """Rule-based extraction from line patterns and date ranges."""
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
        positions: list[dict[str, str]] = []

        for idx, line in enumerate(lines):
            date_match = DATE_RANGE_PATTERN.search(line)
            if not date_match:
                continue

            start_date = date_match.group(1)
            end_date = date_match.group(2)
            context = " ".join(lines[max(0, idx - 2) : min(len(lines), idx + 2)])

            company = ""
            for org in orgs:
                if org.lower() in context.lower():
                    company = org
                    break

            role = lines[idx - 1] if idx > 0 else ""
            if DATE_RANGE_PATTERN.search(role):
                role = ""

            positions.append(
                {
                    "company": company or "Unknown",
                    "role": role or "Unknown",
                    "start": start_date,
                    "end": end_date,
                    "source_line": line,
                }
            )

        return positions

    @staticmethod
    def extract_explicit_years_experience(raw_text: str) -> float | None:
        match = YEARS_EXPERIENCE_PATTERN.search(raw_text)
        if not match:
            return None
        return float(match.group(1))


EXTRACTION_EXAMPLE = {
    "candidate_id": "cand_001",
    "skills_normalized": ["Python", "NLP", "spaCy", "SQL", "Scikit-learn"],
    "education": [
        {
            "degree": "Master's",
            "institution": "ABC University",
            "source_line": "M.Tech in Computer Science, ABC University, 2022",
        }
    ],
    "experience": [
        {
            "company": "XYZ Analytics",
            "role": "NLP Engineer",
            "start": "Jan 2021",
            "end": "Present",
            "source_line": "Jan 2021 - Present",
        }
    ],
}

