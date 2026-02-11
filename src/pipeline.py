"""End-to-end orchestration pipeline for resume screening and matching."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re
from typing import Any

import pandas as pd

from .database import SQLStorage
from .ingestion import DocumentIngestor
from .jd_processing import JobDescriptionProcessor
from .matching import ResumeJobMatcher
from .normalization import calculate_experience_years, normalize_education, normalize_skills, parsed_records_to_dataframes
from .parsing import ResumeParser
from .preprocessing import TextPreprocessor
from .classification import CandidateMatchClassifier
from .genai_poc import FreeGenAIPOC


EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}")


class ResumeScreeningPipeline:
    """Runs full pipeline from document ingestion to SQL persistence."""

    def __init__(self) -> None:
        self.preprocessor = TextPreprocessor()
        self.parser = ResumeParser(self.preprocessor.nlp)
        self.jd_processor = JobDescriptionProcessor(self.preprocessor)
        self.matcher = ResumeJobMatcher()
        self.classifier = CandidateMatchClassifier()
        self.genai = FreeGenAIPOC()
        self.storage = SQLStorage()

    @staticmethod
    def _extract_contact_fields(raw_text: str) -> dict[str, str | None]:
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        full_name = lines[0] if lines else None
        email_match = EMAIL_PATTERN.search(raw_text)
        phone_match = PHONE_PATTERN.search(raw_text)
        return {
            "full_name": full_name,
            "email": email_match.group(0) if email_match else None,
            "phone": phone_match.group(0) if phone_match else None,
        }

    def run(self, resume_dir: str | Path, job_id: str, job_title: str, job_description_text: str) -> dict[str, Any]:
        self.storage.initialize_schema()

        ingestor = DocumentIngestor(prefer_pdf_backend="pymupdf")
        docs = ingestor.load_batch(resume_dir)

        parsed_candidates: list[dict[str, Any]] = []

        for doc in docs:
            if doc.ingestion_status != "success" or not doc.raw_text.strip():
                continue

            preprocessed = self.preprocessor.preprocess(doc.raw_text)
            parsed = self.parser.parse_resume(
                candidate_id=doc.candidate_id,
                raw_text=doc.raw_text,
                preprocessed_text=str(preprocessed["cleaned_text"]),
            )

            skills = normalize_skills(parsed.skills_normalized)
            education = normalize_education(parsed.education)
            years_experience = (
                parsed.explicit_years_experience
                if parsed.explicit_years_experience is not None
                else calculate_experience_years(parsed.experience)
            )

            contact = self._extract_contact_fields(doc.raw_text)

            candidate_record = {
                "candidate_id": doc.candidate_id,
                "resume_filename": doc.filename,
                "resume_text": doc.raw_text,
                "processed_text": str(preprocessed["filtered_text"]),
                "skills": skills,
                "education": education,
                "experience": parsed.experience,
                "years_experience": years_experience,
                **contact,
            }
            parsed_candidates.append(candidate_record)

            self.storage.insert_candidate(candidate_record)
            self.storage.insert_candidate_details(
                candidate_id=doc.candidate_id,
                skills=skills,
                education=education,
                experience=parsed.experience,
            )

        parsed_job = self.jd_processor.parse(job_id=job_id, title=job_title, text=job_description_text)
        self.storage.insert_job(asdict(parsed_job))

        ranking_df = self.matcher.rank_candidates(parsed_job=parsed_job, candidate_records=parsed_candidates)
        self.storage.insert_matching_scores(job_id=job_id, match_df=ranking_df)

        pred_df = ranking_df.copy()
        classification_metrics: dict[str, Any] = {}

        if len(ranking_df) >= 6:
            weak_supervised_df = self.classifier.generate_weak_supervision_labels(ranking_df)
            try:
                cls_artifacts = self.classifier.train(weak_supervised_df)
                classification_metrics = cls_artifacts.metrics
                pred_df["predicted_label"] = self.classifier.predict(pred_df)
            except ValueError:
                pred_df["predicted_label"] = pred_df["match_category"]
        else:
            pred_df["predicted_label"] = pred_df["match_category"]

        pred_df["confidence"] = 0.0
        self.storage.insert_classification_results(job_id=job_id, classification_df=pred_df, model_name="RandomForest")

        candidate_summaries: list[dict[str, str]] = []
        for candidate in parsed_candidates:
            profile = (
                f"Candidate ID: {candidate['candidate_id']}\n"
                f"Years Experience: {candidate['years_experience']}\n"
                f"Skills: {', '.join(candidate['skills'])}\n"
                f"Education: {', '.join([edu.get('degree', '') for edu in candidate['education']])}\n"
            )
            llm_output = self.genai.generate_candidate_insights(
                candidate_profile=profile,
                job_description=job_description_text,
            )
            candidate_summaries.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "summary": llm_output.summary,
                    "skill_gap_analysis": llm_output.skill_gap_analysis,
                }
            )

        dfs = parsed_records_to_dataframes(parsed_candidates)

        return {
            "job": asdict(parsed_job),
            "ranking": ranking_df,
            "classification_metrics": classification_metrics,
            "parsed_dataframes": dfs,
            "llm_outputs": pd.DataFrame(candidate_summaries),
        }
