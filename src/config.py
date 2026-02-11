"""Project-wide configuration and constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESUME_DIR = DATA_DIR / "resumes"
JOB_DIR = DATA_DIR / "jobs"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = PROJECT_ROOT / "data" / "resume_matching.db"

# Canonical skill vocabulary and known aliases.
SKILL_NORMALIZATION_MAP = {
    "python": "Python",
    "python programming": "Python",
    "py": "Python",
    "java": "Java",
    "c++": "C++",
    "sql": "SQL",
    "mysql": "SQL",
    "postgresql": "SQL",
    "sqlite": "SQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "keras": "Keras",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "spacy": "spaCy",
    "bert": "BERT",
    "transformers": "Transformers",
    "hugging face": "Transformers",
    "llm": "LLM",
    "large language models": "LLM",
    "genai": "GenAI",
    "generative ai": "GenAI",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "deep learning": "Deep Learning",
    "data science": "Data Science",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "streamlit": "Streamlit",
    "flask": "Flask",
    "fastapi": "FastAPI",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "azure": "Azure",
    "gcp": "GCP",
    "git": "Git",
    "excel": "Excel",
}

# Expand canonical vocabulary for keyword/phrase matching.
SKILL_LEXICON = sorted(set(SKILL_NORMALIZATION_MAP.keys()) | set(SKILL_NORMALIZATION_MAP.values()))

EDUCATION_MAP = {
    "bachelor": "Bachelor's",
    "bachelors": "Bachelor's",
    "b.e": "Bachelor's",
    "b.tech": "Bachelor's",
    "bs": "Bachelor's",
    "b.sc": "Bachelor's",
    "master": "Master's",
    "masters": "Master's",
    "m.e": "Master's",
    "m.tech": "Master's",
    "ms": "Master's",
    "m.sc": "Master's",
    "mba": "Master's",
    "phd": "PhD",
    "doctorate": "PhD",
    "high school": "High School",
}

ROLE_KEYWORDS = [
    "data scientist",
    "machine learning engineer",
    "nlp engineer",
    "ai engineer",
    "software engineer",
    "data analyst",
    "business analyst",
    "backend engineer",
]

CLASSIFICATION_THRESHOLDS = {
    "strong_min": 0.75,
    "medium_min": 0.45,
}

DEFAULT_SPACY_MODEL = "en_core_web_sm"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GENAI_MODEL = "google/flan-t5-small"
