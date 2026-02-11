# Intelligent Resume Screening & Job Matching System
**Project Report (MSc Viva / Interview Edition)**

## 1. Abstract
Recruitment teams often spend significant time manually screening unstructured resumes, leading to delays and inconsistent candidate evaluation. This project delivers an end-to-end open-source system that ingests resumes (`PDF`, `DOC`, `DOCX`), extracts structured candidate intelligence (skills, education, experience), matches candidates against job descriptions using both lexical and semantic NLP, classifies fit level (`Strong`, `Medium`, `Weak`), generates recruiter-facing GenAI insights, stores outputs in SQL, and visualizes hiring analytics in Streamlit.

## 2. Problem Statement
Manual resume screening has three core limitations:
1. Low scalability with high candidate volume.
2. Subjective and inconsistent shortlisting.
3. Limited explainability in why candidates are selected or rejected.

The project addresses these limitations through reproducible NLP + ML scoring with auditable intermediate features (`skill_overlap`, `experience_gap`, similarity scores).

## 3. Objectives
1. Build a pipeline to parse resumes from multiple document formats.
2. Extract and normalize key candidate entities.
3. Perform job-resume matching using TF-IDF and Sentence-BERT.
4. Rank candidates and assign fit categories.
5. Provide GenAI-based candidate summaries and skill-gap analysis without paid APIs.
6. Persist data in SQL and expose recruiter dashboards.

## 4. Tech Stack (100% Free/Open-Source)
- Language: Python
- Data/ML: Pandas, NumPy, Scikit-learn
- NLP: spaCy, Sentence-Transformers (all-MiniLM-L6-v2)
- GenAI POC: FLAN-T5-small (local, open-source)
- Database: SQLite
- Visualization: Streamlit + Plotly
- Document parsing: PyMuPDF, pdfplumber, python-docx

## 5. High-Level Architecture
```text
Resume Ingestion -> Text Preprocessing -> Resume Parsing -> Data Normalization
      + Job Description Parsing -> Matching Engine -> ML Classification
      -> GenAI Insights -> SQL Storage -> Streamlit Dashboard
```

## 6. Methodology
### 6.1 Ingestion
- Extracts text from `PDF` using PyMuPDF with pdfplumber fallback.
- Extracts text from `DOCX` using python-docx.
- Supports legacy `DOC` via `antiword` (if installed).

### 6.2 NLP Preprocessing
- Lowercasing
- Punctuation/noise cleanup
- Tokenization
- Stop-word removal
- Lemmatization

### 6.3 Entity Extraction
- Skills: lexicon matching + spaCy PhraseMatcher + NER-assisted mapping.
- Education: degree regex + institution identification.
- Experience: rule-based date-range extraction and role/company context capture.

### 6.4 Normalization
- Skill canonicalization (`python programming` -> `Python`).
- Degree normalization (`MS`, `M.Tech` -> `Master's`).
- Experience computation from date ranges (month-level accumulation).

### 6.5 Matching and Ranking
- TF-IDF cosine similarity (baseline).
- Sentence-BERT cosine similarity (semantic layer).
- Weighted final score + skill overlap + experience gap.
- Rank assignment and category mapping.

### 6.6 Classification
- Features: `final_similarity`, `skill_overlap`, `experience_gap`.
- Model: RandomForestClassifier (Scikit-learn).
- Output labels: `Strong match`, `Medium match`, `Weak match`.

### 6.7 GenAI POC
- Local instruction model (`google/flan-t5-small`) for:
  - Candidate summaries
  - Missing/weak skill analysis
- Includes robust fallback logic to preserve recruiter utility when generation quality is low.

### 6.8 Storage and Analytics
- Normalized entities and scoring results stored in SQLite.
- Streamlit dashboard provides:
  - Candidate ranking table
  - Skill-match heatmap
  - Match category distribution

## 7. Database Design
Core tables:
- `candidates`
- `candidate_skills`
- `candidate_education`
- `candidate_experience`
- `job_descriptions`
- `job_required_skills`
- `matching_scores`
- `classification_results`

## 8. Demonstration Run Summary
Validated with mixed-format demo resumes and sample JD.
- Candidates processed: 6
- Matching results written: 6
- Classification results written: 6
- Ranked output generated: `data/processed/JD001_ranking.csv`
- GenAI insight output generated: `data/processed/JD001_llm_outputs.csv`

Top-ranked candidate in sample run:
- `candidate_01`, final similarity `0.5474`, category `Medium match`

## 9. Business Impact
- Reduces manual screening time through automated shortlisting.
- Improves consistency and auditability of hiring decisions.
- Provides actionable recruiter insights with skill-gap transparency.

## 10. Limitations
- Resume formatting variance can affect rule-based extraction.
- Label quality for classifier depends on training-label quality.
- Small local LLMs can produce low-fidelity outputs without guardrails.

## 11. Future Enhancements
1. Human-validated labels and active learning loop.
2. RAG-based recruiter Q&A over candidate profiles/JDs.
3. ATS integrations (Greenhouse, Lever, Workday).
4. Bias/fairness diagnostics and explainability reports.
5. Multilingual parsing and domain-adaptive skill taxonomies.

## 12. Viva/Interview Defense Points
1. Why hybrid extraction (rules + NER)?
   - Rules provide deterministic control; NER improves coverage.
2. Why TF-IDF + BERT together?
   - TF-IDF is fast/interpretable; BERT adds semantic similarity.
3. Why explicit features (`skill_overlap`, `experience_gap`)?
   - Better explainability for recruiters and model debugging.
4. Why SQLite?
   - Lightweight, reproducible, no infrastructure dependency.
5. How is GenAI made production-safe?
   - Open-source local inference + quality checks + deterministic fallback.

## 13. Conclusion
The project demonstrates a complete and interview-defensible NLP system lifecycle: from unstructured document ingestion to explainable ranking, machine-learning classification, SQL persistence, and stakeholder-ready analytics. It is fully reproducible with free/open-source tools and designed for practical recruiter workflows.
