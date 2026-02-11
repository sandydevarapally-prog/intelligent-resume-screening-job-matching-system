# Intelligent Resume Screening & Job Matching System

**Duration:** Aug 2023 - Dec 2023  
**License:** MIT  
**Core Tech:** Python, Pandas, NumPy, Scikit-learn, spaCy, Sentence-BERT, SQLite, Streamlit

## GitHub Packaging
- Viva-ready project report: `PROJECT_REPORT.md`
- Resume summary sheet: `docs/resume_project_summary.md`
- Contribution guide: `CONTRIBUTING.md`
- License: `LICENSE`
- One-command demo runner (PowerShell): `scripts/run_demo.ps1`

## Objective
Build an end-to-end NLP + ML pipeline that ingests resumes (`PDF`, `DOC`, `DOCX`), extracts structured candidate data, matches candidates to job descriptions, ranks them by relevance, classifies fit levels, generates LLM-based recruiter insights, stores outputs in SQL, and visualizes hiring analytics.

## Step 1: System Architecture

### High-level architecture (text diagram)
```text
[Resume Files: PDF/DOC/DOCX]      [Job Description Text]
              |                               |
              v                               v
       Document Ingestion             JD Processing Module
              |                               |
              v                               v
       Text Preprocessing (spaCy tokenizer, stop-word removal, lemmatization)
              |
              v
   Resume Parsing & Entity Extraction (skills, education, experience)
              |
              v
     Data Normalization (skill canonicalization, degree mapping, exp years)
              |
              v
   Matching Engine (TF-IDF + Sentence-BERT + cosine + ranking features)
              |
              v
    Classification Model (Strong / Medium / Weak using Scikit-learn)
              |
              v
     GenAI POC (candidate summary + missing/weak skills)
              |
              v
      SQL Storage (SQLite schema + query layer)
              |
              v
      Streamlit Dashboard / Power BI export
```

### End-to-end data flow
1. Resume files are uploaded into `data/resumes/`.
2. Ingestion module reads each file and extracts text.
3. spaCy preprocessing creates cleaned, tokenized, lemmatized text.
4. Parser extracts structured fields: skills, education, work experience, years.
5. Normalizer standardizes skills/degrees and computes experience duration.
6. JD processor extracts required skills/experience and creates comparable text.
7. Matching engine computes TF-IDF and BERT cosine similarities and ranks candidates.
8. Classifier predicts `Strong match`, `Medium match`, or `Weak match`.
9. Local open-source LLM generates recruiter-facing summaries and skill-gap notes.
10. Results are persisted into SQLite tables.
11. Streamlit dashboard displays ranking, skill heatmap, and category distribution.

### Recommended project structure
```text
Intelligent Resume Screening & Job Matching System/
|-- app/
|   `-- streamlit_app.py
|-- data/
|   |-- jobs/
|   |   `-- sample_jd.txt
|   |-- processed/
|   `-- resumes/
|-- docs/
|   `-- resume_project_summary.md
|-- sql/
|   `-- schema.sql
|-- scripts/
|   `-- generate_demo_resumes.py
|-- src/
|   |-- __init__.py
|   |-- classification.py
|   |-- config.py
|   |-- database.py
|   |-- genai_poc.py
|   |-- ingestion.py
|   |-- jd_processing.py
|   |-- matching.py
|   |-- normalization.py
|   |-- parsing.py
|   |-- pipeline.py
|   |-- preprocessing.py
|   `-- utils.py
|-- requirements.txt
`-- run_pipeline.py
```

## Setup
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Generate Demo Data (Optional)
```bash
python scripts/generate_demo_resumes.py
```
This creates mixed-format sample resumes in `data/resumes/` (`PDF` + `DOCX`).

## Step 2: Document Ingestion
Implemented in `src/ingestion.py`.
- PDF ingestion via `PyMuPDF` and fallback `pdfplumber`
- DOCX ingestion via `python-docx`
- DOC ingestion via open-source `antiword` if installed
- Batch processing with per-file success/failure capture

## Step 3: Text Preprocessing (spaCy)
Implemented in `src/preprocessing.py`.
- Lowercasing: removes case variance (`Python` vs `python`)
- Punctuation cleanup: reduces formatting noise
- Tokenization: transforms resume text into analyzable units
- Stop-word removal: focuses on informative terms
- Lemmatization: normalizes inflected words (`developed` -> `develop`)

## Step 4: Resume Parsing & Entity Extraction
Implemented in `src/parsing.py`.
- Skills: keyword lexicon + spaCy `PhraseMatcher` + NER-assisted mapping
- Education: degree regex + ORG entity mapping for institutions
- Experience: date-range rules + contextual role/company extraction
- Explicit years: regex extraction for patterns like `3+ years experience`

Example extraction structure is provided as `EXTRACTION_EXAMPLE` in `src/parsing.py`.

## Step 5: Data Normalization
Implemented in `src/normalization.py`.
- Skill normalization (`python programming` -> `Python`)
- Degree normalization (`M.Tech`, `MS` -> `Master's`)
- Experience duration calculation from date ranges with month-level union
- Flattening into Pandas DataFrames for candidates, skills, education, experience

## Step 6: Job Description Processing
Implemented in `src/jd_processing.py`.
- Required skill extraction from skill lexicon
- Required experience extraction with regex
- Role keyword extraction for role-specific relevance
- TF-IDF vectorization helper for JD text comparisons

## Step 7: Job-Resume Matching (NLP + Transformers)
Implemented in `src/matching.py`.
- TF-IDF baseline cosine similarity
- Sentence-BERT embedding cosine similarity (`all-MiniLM-L6-v2`)
- Weighted final score and rank generation
- Feature outputs: `final_similarity`, `skill_overlap`, `experience_gap`

### TF-IDF vs BERT trade-off
- TF-IDF: fast, interpretable, lightweight, weaker semantic understanding
- BERT: semantic and context-aware, better for paraphrases, heavier compute cost

## Step 8: ML-Based Classification
Implemented in `src/classification.py`.
- Labels: `Strong match`, `Medium match`, `Weak match`
- Features: `final_similarity`, `skill_overlap`, `experience_gap`
- Uses train-test split and `RandomForestClassifier`
- Evaluation: accuracy, classification report, confusion matrix, feature importance

## Step 9: GenAI / LLM POC (No paid APIs)
Implemented in `src/genai_poc.py`.
- Open-source local model: `google/flan-t5-small`
- Prompt templates for:
  - Candidate summary generation
  - Missing/weak skill analysis vs JD
- Quality-guarded fallback summary/gap generator when local model output is low-confidence/noisy

Recruiter value: faster shortlist review with consistent summary and gap reasoning.

## Step 10: SQL Storage
Implemented in `sql/schema.sql` and `src/database.py`.

Tables:
- `candidates`
- `candidate_skills`
- `candidate_education`
- `candidate_experience`
- `job_descriptions`
- `job_required_skills`
- `matching_scores`
- `classification_results`

Python API supports insert + query workflows for pipeline and dashboard consumption.

## Step 11: Dashboard & Visualization
Implemented in `app/streamlit_app.py`.
- Candidate ranking table
- Skill match heatmap
- Match category distribution

Run:
```bash
streamlit run app/streamlit_app.py
```

Power BI option:
- Connect Power BI to SQLite (`data/resume_matching.db`) through ODBC/connector
- Build visuals from `matching_scores` + join tables

## Step 12: Final Output (Resume/Interview Package)
See `docs/resume_project_summary.md` for:
- Resume-ready project description
- Key achievements
- Business impact
- Limitations
- Future enhancements (RAG, ATS integration, active learning)

## Run Full Pipeline
```bash
python run_pipeline.py \
  --resume_dir data/resumes \
  --job_id JD001 \
  --job_title "NLP Engineer" \
  --job_description_file data/jobs/sample_jd.txt
```

Outputs:
- SQLite DB: `data/resume_matching.db`
- Ranking CSV: `data/processed/JD001_ranking.csv`
- GenAI insights CSV: `data/processed/JD001_llm_outputs.csv`

## Notes for MSc Evaluation
- Demonstrates complete lifecycle: unstructured docs -> NLP extraction -> ML scoring -> persistence -> analytics
- Combines symbolic/rule-based NLP with semantic embeddings and supervised ML
- Includes explainable intermediate features (`skill_overlap`, `experience_gap`) for interview discussion
