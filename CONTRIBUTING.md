# Contributing Guide

## 1. Setup
1. Install Python 3.11+.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Install spaCy model:
   - `python -m spacy download en_core_web_sm`

## 2. Local Demo Run
1. Generate demo resumes:
   - `python scripts/generate_demo_resumes.py`
2. Run pipeline:
   - `python run_pipeline.py --resume_dir data/resumes --job_id JD001 --job_title "NLP Engineer" --job_description_file data/jobs/sample_jd.txt`
3. Launch dashboard:
   - `streamlit run app/streamlit_app.py`

## 3. Coding Standards
- Keep modules focused and reusable.
- Add docstrings for public classes/functions.
- Prefer explicit feature engineering outputs for explainability.
- Preserve open-source-only dependency policy.

## 4. Pull Request Checklist
1. Explain the change and rationale.
2. Confirm pipeline still runs end-to-end.
3. Confirm no secrets, local paths, or large binaries are committed.
4. Update documentation if behavior changes.

## 5. Reporting Issues
When opening issues, include:
- Expected behavior
- Actual behavior
- Reproduction steps
- Relevant logs/errors
- Environment details (OS, Python version)
