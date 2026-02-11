-- SQL schema for intelligent resume screening system.

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    full_name TEXT,
    email TEXT,
    phone TEXT,
    resume_filename TEXT,
    resume_text TEXT,
    years_experience REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS candidate_skills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL,
    skill TEXT NOT NULL,
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id)
);

CREATE TABLE IF NOT EXISTS candidate_education (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL,
    degree TEXT,
    institution TEXT,
    source_line TEXT,
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id)
);

CREATE TABLE IF NOT EXISTS candidate_experience (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL,
    company TEXT,
    role TEXT,
    start_date TEXT,
    end_date TEXT,
    source_line TEXT,
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id)
);

CREATE TABLE IF NOT EXISTS job_descriptions (
    job_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    cleaned_text TEXT,
    required_years_experience REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS job_required_skills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    skill TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES job_descriptions(job_id)
);

CREATE TABLE IF NOT EXISTS matching_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    rank INTEGER,
    tfidf_similarity REAL,
    bert_similarity REAL,
    final_similarity REAL,
    skill_overlap REAL,
    experience_gap REAL,
    match_category TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(job_id) REFERENCES job_descriptions(job_id),
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id)
);

CREATE TABLE IF NOT EXISTS classification_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    predicted_label TEXT,
    model_name TEXT,
    confidence REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(job_id) REFERENCES job_descriptions(job_id),
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id)
);
