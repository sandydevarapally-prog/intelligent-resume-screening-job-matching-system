"""Free-tier-friendly GenAI POC using local open-source models."""

from __future__ import annotations

from dataclasses import dataclass
import re
try:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    AutoModelForSeq2SeqLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]

from .config import DEFAULT_GENAI_MODEL, SKILL_NORMALIZATION_MAP


SUMMARY_PROMPT_TEMPLATE = """
You are an HR AI assistant.
Create a concise candidate summary in exactly 4 bullets.
Candidate Profile:
{candidate_profile}
Job Description:
{job_description}
Focus on: core strengths, relevant experience, top skills, and role fit.
Output format:
- Strengths:
- Experience Fit:
- Skill Fit:
- Overall Fit:
""".strip()

SKILL_GAP_PROMPT_TEMPLATE = """
You are an HR AI assistant.
Compare the candidate profile against the job requirements.
Candidate Profile:
{candidate_profile}
Job Requirements:
{job_description}
Return:
1) Missing skills
2) Weak or low-evidence skills
3) Suggested upskilling priorities (top 3)
Keep output short and recruiter-friendly.
Output format:
Missing skills: ...
Weak skills: ...
Upskilling priorities: ...
""".strip()


@dataclass
class GenAIOutput:
    summary: str
    skill_gap_analysis: str
    model_used: str
    fallback_used: bool


class FreeGenAIPOC:
    """Prompt-based local generation for recruiter assistance."""

    def __init__(self, model_name: str = DEFAULT_GENAI_MODEL) -> None:
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.fallback_used = False

    def _load_generator(self):
        if self.tokenizer is not None and self.model is not None:
            return self.tokenizer, self.model
        if AutoTokenizer is None or AutoModelForSeq2SeqLM is None or torch is None:
            self.fallback_used = True
            self.tokenizer = None
            self.model = None
            return self.tokenizer, self.model
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        except Exception:
            self.fallback_used = True
            self.tokenizer = None
            self.model = None
        return self.tokenizer, self.model

    def _generate(self, prompt: str, max_tokens: int = 180) -> str:
        tokenizer, model = self._load_generator()
        if tokenizer is None or model is None:
            return self._fallback_generation(prompt)

        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    num_beams=4,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        except Exception:
            self.fallback_used = True
            return self._fallback_generation(prompt)

    @staticmethod
    def _is_low_quality(text: str) -> bool:
        cleaned = (text or "").strip()
        if len(cleaned.split()) < 8:
            return True
        if cleaned.endswith(":"):
            return True
        if cleaned in {"1.", "(ii)", "Skill Fit:", "Work Fit:", "Competitors"}:
            return True
        return False

    @staticmethod
    def _extract_years(text: str) -> float | None:
        match = re.search(r"Years Experience:\s*(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None

        match = re.search(r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", text, flags=re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
        return None

    @staticmethod
    def _normalize_skill(skill: str) -> str:
        key = skill.strip().lower()
        return SKILL_NORMALIZATION_MAP.get(key, skill.strip().title())

    def _extract_skills(self, text: str) -> list[str]:
        lower = text.lower()
        found = []
        for alias, canonical in SKILL_NORMALIZATION_MAP.items():
            if alias in lower:
                found.append(canonical)
        # Deduplicate while preserving order.
        seen = set()
        out = []
        for skill in found:
            if skill not in seen:
                seen.add(skill)
                out.append(skill)
        return out

    def _heuristic_summary(self, candidate_profile: str, job_description: str) -> str:
        candidate_skills = self._extract_skills(candidate_profile)
        required_skills = self._extract_skills(job_description)
        matched = sorted(set(candidate_skills) & set(required_skills))
        missing = sorted(set(required_skills) - set(candidate_skills))

        cand_years = self._extract_years(candidate_profile) or 0.0
        req_years = self._extract_years(job_description)
        exp_fit = "meets or exceeds" if req_years is None or cand_years >= req_years else "below"

        if required_skills:
            ratio = len(matched) / len(required_skills)
            overall = "High" if ratio >= 0.7 else "Moderate" if ratio >= 0.4 else "Low"
        else:
            overall = "Moderate"

        return (
            f"- Strengths: {', '.join(matched[:4]) if matched else ', '.join(candidate_skills[:4]) or 'General technical background'}.\n"
            f"- Experience Fit: {cand_years:.1f} years; requirement fit is {exp_fit}.\n"
            f"- Skill Fit: {len(matched)} matched of {len(required_skills)} required skills.\n"
            f"- Overall Fit: {overall} fit; key missing areas include {', '.join(missing[:3]) or 'no major gaps'}."
        )

    def _heuristic_gap(self, candidate_profile: str, job_description: str) -> str:
        candidate_skills = set(self._extract_skills(candidate_profile))
        required_skills = set(self._extract_skills(job_description))
        missing = sorted(required_skills - candidate_skills)
        weak = sorted((required_skills & candidate_skills) - {"Python", "SQL"})

        priorities = missing[:3]
        if not priorities:
            priorities = weak[:3]
        if not priorities:
            priorities = ["Project portfolio depth", "Domain-specific case studies", "Interview readiness"]

        return (
            f"Missing skills: {', '.join(missing) if missing else 'None major'}.\n"
            f"Weak skills: {', '.join(weak) if weak else 'Not explicitly weak from available resume evidence'}.\n"
            f"Upskilling priorities: {', '.join(priorities)}."
        )

    @staticmethod
    def _fallback_generation(prompt: str) -> str:
        """Deterministic fallback if model is unavailable."""
        # Keep recruiter utility even without model downloads.
        short = prompt.replace("\n", " ")
        return f"LLM fallback response: summarize key alignment and skill gaps from input context. Context preview: {short[:220]}..."

    def generate_candidate_insights(self, candidate_profile: str, job_description: str) -> GenAIOutput:
        summary_prompt = SUMMARY_PROMPT_TEMPLATE.format(
            candidate_profile=candidate_profile,
            job_description=job_description,
        )
        gap_prompt = SKILL_GAP_PROMPT_TEMPLATE.format(
            candidate_profile=candidate_profile,
            job_description=job_description,
        )

        summary = self._generate(summary_prompt)
        skill_gap_analysis = self._generate(gap_prompt)

        if self._is_low_quality(summary):
            self.fallback_used = True
            summary = self._heuristic_summary(candidate_profile, job_description)
        if self._is_low_quality(skill_gap_analysis):
            self.fallback_used = True
            skill_gap_analysis = self._heuristic_gap(candidate_profile, job_description)

        return GenAIOutput(
            summary=summary,
            skill_gap_analysis=skill_gap_analysis,
            model_used=self.model_name,
            fallback_used=self.fallback_used,
        )


GENAI_POC_VALUE = (
    "Recruiters receive quick shortlist-ready narratives and explicit skill-gap highlights, "
    "reducing manual screening time and improving consistency across reviewers."
)

GENAI_EXAMPLE_INPUT = {
    "candidate_profile": "3.5 years NLP engineer, Python, spaCy, BERT, SQL, deployed resume parser APIs.",
    "job_description": "Need NLP engineer with 3+ years, Python, transformers, SQL, Streamlit dashboarding.",
}

GENAI_EXAMPLE_OUTPUT = {
    "summary": "Strong NLP profile with production Python skills and transformer experience; aligns with core JD stack.",
    "skill_gap_analysis": "Potential weak area: limited explicit dashboard ownership; recommend Streamlit/Power BI depth.",
}
