"""Generate demo resume files in PDF and DOCX formats."""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF
from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESUME_DIR = PROJECT_ROOT / "data" / "resumes"


RESUMES = [
    {
        "filename": "candidate_01.pdf",
        "name": "Aarav Mehta",
        "email": "aarav.mehta@example.com",
        "phone": "+1 415-555-0111",
        "summary": "NLP Engineer with 4 years of experience building resume parsers and job matching systems.",
        "skills": "Python, SQL, NLP, spaCy, BERT, Scikit-learn, Streamlit, Docker",
        "education": "M.Tech in Computer Science, ABC University, 2020",
        "experience": [
            "NLP Engineer | InsightAI Labs",
            "Jan 2021 - Present",
            "Built semantic matching pipelines using transformer embeddings.",
        ],
    },
    {
        "filename": "candidate_02.docx",
        "name": "Maya Johnson",
        "email": "maya.johnson@example.com",
        "phone": "+1 312-555-0142",
        "summary": "Data Scientist with 5 years experience in ML and analytics applications.",
        "skills": "Python, SQL, Pandas, NumPy, Machine Learning, Power BI, AWS",
        "education": "MS in Data Science, State University, 2019",
        "experience": [
            "Senior Data Scientist | Delta Analytics",
            "Feb 2020 - Present",
            "Developed production ML models and stakeholder dashboards.",
        ],
    },
    {
        "filename": "candidate_03.pdf",
        "name": "Rohan Kapoor",
        "email": "rohan.kapoor@example.com",
        "phone": "+1 646-555-0183",
        "summary": "Machine Learning Engineer with 3+ years in NLP and backend deployment.",
        "skills": "Python programming, SQL, Transformers, FastAPI, PyTorch, spaCy",
        "education": "B.Tech in Information Technology, Tech Institute, 2021",
        "experience": [
            "ML Engineer | Nova Systems",
            "Jun 2021 - Present",
            "Implemented entity extraction services and API integration.",
        ],
    },
    {
        "filename": "candidate_04.docx",
        "name": "Emily Zhang",
        "email": "emily.zhang@example.com",
        "phone": "+1 206-555-0199",
        "summary": "Software Engineer transitioning to NLP roles with strong backend fundamentals.",
        "skills": "Java, Python, SQL, Flask, Docker, Git",
        "education": "Bachelor of Engineering in Computer Science, Metro College, 2018",
        "experience": [
            "Software Engineer | Quantum Retail",
            "Jul 2018 - Dec 2022",
            "Built microservices and data workflows for retail systems.",
        ],
    },
    {
        "filename": "candidate_05.pdf",
        "name": "Noah Williams",
        "email": "noah.williams@example.com",
        "phone": "+1 917-555-0166",
        "summary": "Business Analyst with 2 years in reporting and stakeholder communication.",
        "skills": "SQL, Excel, Tableau, Power BI, Python",
        "education": "B.Sc in Statistics, City College, 2022",
        "experience": [
            "Business Analyst | Apex Insights",
            "Aug 2022 - Present",
            "Produced analytics reports and KPI dashboards.",
        ],
    },
    {
        "filename": "candidate_06.docx",
        "name": "Priya Nair",
        "email": "priya.nair@example.com",
        "phone": "+1 408-555-0125",
        "summary": "AI Engineer with 6 years across NLP, recommendation, and cloud deployment.",
        "skills": "Python, SQL, NLP, BERT, Transformers, Scikit-learn, AWS, Kubernetes",
        "education": "PhD in Computer Science, Global University, 2017",
        "experience": [
            "AI Engineer | Synapse Tech",
            "Jan 2019 - Present",
            "Led LLM-based candidate profiling and skill-gap analysis initiatives.",
        ],
    },
]


def _compose_text(resume: dict[str, object]) -> str:
    exp_lines = "\n".join(resume["experience"])
    return (
        f"{resume['name']}\n"
        f"Email: {resume['email']}\n"
        f"Phone: {resume['phone']}\n\n"
        f"Summary\n{resume['summary']}\n\n"
        f"Skills\n{resume['skills']}\n\n"
        f"Education\n{resume['education']}\n\n"
        f"Experience\n{exp_lines}\n"
    )


def create_pdf(path: Path, text: str) -> None:
    doc = fitz.open()
    page = doc.new_page()
    rect = fitz.Rect(50, 50, 550, 800)
    page.insert_textbox(rect, text, fontsize=11, fontname="helv")
    doc.save(path)
    doc.close()


def create_docx(path: Path, text: str) -> None:
    document = Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    document.save(path)


def main() -> None:
    RESUME_DIR.mkdir(parents=True, exist_ok=True)

    for resume in RESUMES:
        text = _compose_text(resume)
        out_path = RESUME_DIR / str(resume["filename"])

        if out_path.suffix.lower() == ".pdf":
            create_pdf(out_path, text)
        else:
            create_docx(out_path, text)

    print(f"Generated {len(RESUMES)} demo resumes in {RESUME_DIR}")


if __name__ == "__main__":
    main()
