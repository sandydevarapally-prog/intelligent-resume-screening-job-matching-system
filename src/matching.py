"""Resume-to-job matching with TF-IDF and Sentence-BERT embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None  # type: ignore[assignment]

from .config import CLASSIFICATION_THRESHOLDS, DEFAULT_EMBEDDING_MODEL


@dataclass
class MatchResult:
    candidate_id: str
    tfidf_similarity: float
    bert_similarity: float
    final_similarity: float
    skill_overlap: float
    experience_gap: float
    match_category: str


class ResumeJobMatcher:
    """Computes similarity and ranking scores between resumes and a JD."""

    def __init__(self, embedding_model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.embedding_model_name = embedding_model_name
        self.embedding_model: Any | None = None
        self.bert_available = SentenceTransformer is not None

    def _get_embedding_model(self):
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed.")
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
        return self.embedding_model

    @staticmethod
    def tfidf_similarity(job_text: str, resume_texts: list[str]) -> np.ndarray:
        vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([job_text] + resume_texts)
        job_vec = matrix[0]
        resume_vecs = matrix[1:]
        sims = cosine_similarity(job_vec, resume_vecs).flatten()
        return sims

    def bert_similarity(self, job_text: str, resume_texts: list[str]) -> np.ndarray:
        if not self.bert_available:
            return np.zeros(len(resume_texts))

        try:
            model = self._get_embedding_model()
            job_emb = model.encode([job_text], normalize_embeddings=True)
            resume_emb = model.encode(resume_texts, normalize_embeddings=True)
            sims = cosine_similarity(job_emb, resume_emb).flatten()
            return sims
        except Exception:
            self.bert_available = False
            return np.zeros(len(resume_texts))

    @staticmethod
    def calculate_skill_overlap(candidate_skills: list[str], required_skills: list[str]) -> float:
        if not required_skills:
            return 0.0
        cand_set = {s.lower() for s in candidate_skills}
        req_set = {s.lower() for s in required_skills}
        return round(len(cand_set & req_set) / max(len(req_set), 1), 3)

    @staticmethod
    def calculate_experience_gap(candidate_years: float, required_years: float | None) -> float:
        """Positive means candidate exceeds requirement, negative means gap."""
        if required_years is None:
            return 0.0
        return round(candidate_years - required_years, 2)

    @staticmethod
    def classify_match(score: float) -> str:
        if score >= CLASSIFICATION_THRESHOLDS["strong_min"]:
            return "Strong match"
        if score >= CLASSIFICATION_THRESHOLDS["medium_min"]:
            return "Medium match"
        return "Weak match"

    def rank_candidates(
        self,
        parsed_job: Any,
        candidate_records: list[dict[str, Any]],
        tfidf_weight: float = 0.4,
        bert_weight: float = 0.6,
    ) -> pd.DataFrame:
        """Return ranked candidates with multi-feature scoring."""
        if not candidate_records:
            return pd.DataFrame(
                columns=[
                    "candidate_id",
                    "tfidf_similarity",
                    "bert_similarity",
                    "final_similarity",
                    "skill_overlap",
                    "experience_gap",
                    "match_category",
                    "rank",
                ]
            )

        resume_texts = [rec.get("processed_text", "") for rec in candidate_records]
        tfidf_scores = self.tfidf_similarity(parsed_job.cleaned_text, resume_texts)
        bert_scores = self.bert_similarity(parsed_job.cleaned_text, resume_texts)
        effective_tfidf_weight = tfidf_weight
        effective_bert_weight = bert_weight
        if not self.bert_available:
            effective_tfidf_weight = 1.0
            effective_bert_weight = 0.0

        rows: list[dict[str, Any]] = []
        for idx, record in enumerate(candidate_records):
            tfidf_score = float(tfidf_scores[idx])
            bert_score = float(bert_scores[idx])
            final_score = round(
                (effective_tfidf_weight * tfidf_score) + (effective_bert_weight * bert_score), 4
            )

            skill_overlap = self.calculate_skill_overlap(
                record.get("skills", []),
                parsed_job.required_skills,
            )
            exp_gap = self.calculate_experience_gap(
                float(record.get("years_experience", 0.0)),
                parsed_job.required_years_experience,
            )

            rows.append(
                {
                    "candidate_id": record["candidate_id"],
                    "tfidf_similarity": round(tfidf_score, 4),
                    "bert_similarity": round(bert_score, 4),
                    "final_similarity": final_score,
                    "skill_overlap": skill_overlap,
                    "experience_gap": exp_gap,
                    "match_category": self.classify_match(final_score),
                }
            )

        df = pd.DataFrame(rows).sort_values(by=["final_similarity", "skill_overlap"], ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
        return df.reset_index(drop=True)


TFIDF_VS_BERT_TRADEOFFS = {
    "tfidf": "Fast, interpretable, and lightweight; misses deep semantics and paraphrases.",
    "bert": "Captures contextual meaning and synonyms; higher accuracy but slower and heavier.",
}
