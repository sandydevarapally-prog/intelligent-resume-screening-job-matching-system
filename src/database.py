"""SQLite storage layer for parsed resumes, jobs, and match results."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DB_PATH, PROJECT_ROOT


class SQLStorage:
    """Simple SQLite persistence helper."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize_schema(self, schema_path: str | Path | None = None) -> None:
        schema_path = Path(schema_path) if schema_path else PROJECT_ROOT / "sql" / "schema.sql"
        sql = schema_path.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(sql)
            conn.commit()

    def insert_candidate(self, candidate: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO candidates (
                    candidate_id, full_name, email, phone, resume_filename, resume_text, years_experience
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate["candidate_id"],
                    candidate.get("full_name"),
                    candidate.get("email"),
                    candidate.get("phone"),
                    candidate.get("resume_filename"),
                    candidate.get("resume_text"),
                    candidate.get("years_experience", 0.0),
                ),
            )
            conn.commit()

    def insert_candidate_details(
        self,
        candidate_id: str,
        skills: list[str],
        education: list[dict[str, Any]],
        experience: list[dict[str, Any]],
    ) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM candidate_skills WHERE candidate_id = ?", (candidate_id,))
            conn.execute("DELETE FROM candidate_education WHERE candidate_id = ?", (candidate_id,))
            conn.execute("DELETE FROM candidate_experience WHERE candidate_id = ?", (candidate_id,))

            conn.executemany(
                "INSERT INTO candidate_skills (candidate_id, skill) VALUES (?, ?)",
                [(candidate_id, skill) for skill in skills],
            )

            conn.executemany(
                """
                INSERT INTO candidate_education (candidate_id, degree, institution, source_line)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        candidate_id,
                        edu.get("degree"),
                        edu.get("institution"),
                        edu.get("source_line"),
                    )
                    for edu in education
                ],
            )

            conn.executemany(
                """
                INSERT INTO candidate_experience (candidate_id, company, role, start_date, end_date, source_line)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        candidate_id,
                        exp.get("company"),
                        exp.get("role"),
                        exp.get("start"),
                        exp.get("end"),
                        exp.get("source_line"),
                    )
                    for exp in experience
                ],
            )

            conn.commit()

    def insert_job(self, job: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO job_descriptions (
                    job_id, title, raw_text, cleaned_text, required_years_experience
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    job["job_id"],
                    job["title"],
                    job["raw_text"],
                    job.get("cleaned_text"),
                    job.get("required_years_experience"),
                ),
            )

            conn.execute("DELETE FROM job_required_skills WHERE job_id = ?", (job["job_id"],))
            conn.executemany(
                "INSERT INTO job_required_skills (job_id, skill) VALUES (?, ?)",
                [(job["job_id"], skill) for skill in job.get("required_skills", [])],
            )
            conn.commit()

    def insert_matching_scores(self, job_id: str, match_df: pd.DataFrame) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM matching_scores WHERE job_id = ?", (job_id,))
            rows = []
            for _, row in match_df.iterrows():
                rows.append(
                    (
                        job_id,
                        row["candidate_id"],
                        int(row["rank"]),
                        float(row["tfidf_similarity"]),
                        float(row["bert_similarity"]),
                        float(row["final_similarity"]),
                        float(row["skill_overlap"]),
                        float(row["experience_gap"]),
                        row["match_category"],
                    )
                )

            conn.executemany(
                """
                INSERT INTO matching_scores (
                    job_id, candidate_id, rank, tfidf_similarity, bert_similarity,
                    final_similarity, skill_overlap, experience_gap, match_category
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def insert_classification_results(self, job_id: str, classification_df: pd.DataFrame, model_name: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM classification_results WHERE job_id = ?", (job_id,))
            rows = []
            for _, row in classification_df.iterrows():
                rows.append(
                    (
                        job_id,
                        row["candidate_id"],
                        row["predicted_label"],
                        model_name,
                        float(row.get("confidence", 0.0)),
                    )
                )

            conn.executemany(
                """
                INSERT INTO classification_results (
                    job_id, candidate_id, predicted_label, model_name, confidence
                ) VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def query_candidate_ranking(self, job_id: str) -> pd.DataFrame:
        sql = """
        SELECT
            ms.rank,
            ms.candidate_id,
            c.full_name,
            c.years_experience,
            ms.final_similarity,
            ms.skill_overlap,
            ms.match_category
        FROM matching_scores ms
        JOIN candidates c ON c.candidate_id = ms.candidate_id
        WHERE ms.job_id = ?
        ORDER BY ms.rank ASC
        """
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn, params=[job_id])

    def query_skill_match_matrix(self, job_id: str) -> pd.DataFrame:
        sql = """
        SELECT
            ms.candidate_id,
            jrs.skill,
            CASE WHEN cs.skill IS NOT NULL THEN 1 ELSE 0 END AS has_skill
        FROM matching_scores ms
        JOIN job_required_skills jrs ON jrs.job_id = ms.job_id
        LEFT JOIN candidate_skills cs
            ON cs.candidate_id = ms.candidate_id
            AND lower(cs.skill) = lower(jrs.skill)
        WHERE ms.job_id = ?
        ORDER BY ms.rank ASC
        """
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn, params=[job_id])

    def query_match_category_distribution(self, job_id: str) -> pd.DataFrame:
        sql = """
        SELECT match_category, COUNT(*) AS count
        FROM matching_scores
        WHERE job_id = ?
        GROUP BY match_category
        ORDER BY count DESC
        """
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn, params=[job_id])
