# Resume-Ready Project Summary

## Project Description
Built an **Intelligent Resume Screening & Job Matching System** (Aug 2023-Dec 2023) using open-source NLP/ML tools to automate candidate screening from unstructured resumes and map profiles to job descriptions with explainable ranking.

## Key Achievements
- Engineered ingestion pipeline for batch resume parsing from PDF, DOC, and DOCX formats.
- Implemented hybrid resume parser (rule-based + spaCy) to extract skills, education, work history, and experience years.
- Designed dual matching engine using TF-IDF and Sentence-BERT cosine similarity for semantic ranking.
- Developed Scikit-learn classifier to label candidates as Strong/Medium/Weak match.
- Added local GenAI POC (FLAN-T5) to generate candidate summaries and skill-gap highlights.
- Built SQL-backed analytics pipeline and Streamlit dashboard for recruiter decision support.

## Business Impact
- Reduced manual resume screening effort through automated shortlisting.
- Improved consistency in candidate evaluation with standardized features and scores.
- Enabled faster recruiter turnaround via ranked outputs and LLM-assisted summaries.

## Limitations
- Rule-based experience extraction may miss uncommon resume formats.
- Weakly supervised labels can introduce noise without human-validated training data.
- Local LLM quality depends on model size and available compute.

## Future Enhancements
- Integrate RAG over candidate and JD knowledge base for richer recruiter Q&A.
- Add ATS integrations (Greenhouse, Lever) for end-to-end recruiting workflow.
- Introduce human-in-the-loop feedback and active learning for model calibration.
- Add multilingual resume parsing and fairness/bias diagnostics.
