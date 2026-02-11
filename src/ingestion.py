"""Document ingestion for PDF and DOC/DOCX resumes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging
import subprocess

import fitz  # PyMuPDF
import pdfplumber
from docx import Document

from .utils import clean_whitespace

logger = logging.getLogger(__name__)


@dataclass
class ResumeDocument:
    """In-memory representation of a loaded resume."""

    candidate_id: str
    filename: str
    file_path: str
    raw_text: str
    file_type: str
    ingestion_status: str
    error: str | None = None


class DocumentIngestor:
    """Loads resume files from a directory in batch."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc"}

    def __init__(self, prefer_pdf_backend: str = "pymupdf") -> None:
        if prefer_pdf_backend not in {"pymupdf", "pdfplumber"}:
            raise ValueError("prefer_pdf_backend must be 'pymupdf' or 'pdfplumber'.")
        self.prefer_pdf_backend = prefer_pdf_backend

    def load_batch(self, resume_dir: str | Path) -> list[ResumeDocument]:
        """Load all supported resume files from a folder."""
        resume_path = Path(resume_dir)
        files = sorted([p for p in resume_path.rglob("*") if p.suffix.lower() in self.SUPPORTED_EXTENSIONS])
        documents: list[ResumeDocument] = []

        for file_path in files:
            candidate_id = file_path.stem
            try:
                text = self.load_file(file_path)
                status = "success"
                error = None
            except Exception as exc:  # pragma: no cover - runtime guard
                logger.exception("Failed to parse %s", file_path)
                text = ""
                status = "failed"
                error = str(exc)

            documents.append(
                ResumeDocument(
                    candidate_id=candidate_id,
                    filename=file_path.name,
                    file_path=str(file_path),
                    raw_text=text,
                    file_type=file_path.suffix.lower(),
                    ingestion_status=status,
                    error=error,
                )
            )

        return documents

    def load_file(self, file_path: str | Path) -> str:
        """Load a single resume based on extension."""
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            text = self._load_pdf(file_path)
        elif suffix == ".docx":
            text = self._load_docx(file_path)
        elif suffix == ".doc":
            text = self._load_doc(file_path)
        else:
            raise ValueError(f"Unsupported file extension: {suffix}")

        return clean_whitespace(text)

    def _load_pdf(self, file_path: Path) -> str:
        if self.prefer_pdf_backend == "pymupdf":
            text = self._extract_pdf_with_pymupdf(file_path)
            if text:
                return text
            return self._extract_pdf_with_pdfplumber(file_path)

        text = self._extract_pdf_with_pdfplumber(file_path)
        if text:
            return text
        return self._extract_pdf_with_pymupdf(file_path)

    @staticmethod
    def _extract_pdf_with_pymupdf(file_path: Path) -> str:
        """Extract text from PDF using PyMuPDF."""
        lines: list[str] = []
        with fitz.open(file_path) as doc:
            for page in doc:
                lines.append(page.get_text("text"))
        return "\n".join(lines).strip()

    @staticmethod
    def _extract_pdf_with_pdfplumber(file_path: Path) -> str:
        """Extract text from PDF using pdfplumber."""
        lines: list[str] = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                lines.append(page.extract_text() or "")
        return "\n".join(lines).strip()

    @staticmethod
    def _load_docx(file_path: Path) -> str:
        """Extract text from DOCX using python-docx."""
        doc = Document(file_path)
        return "\n".join([paragraph.text for paragraph in doc.paragraphs if paragraph.text])

    @staticmethod
    def _load_doc(file_path: Path) -> str:
        """
        Parse legacy .doc using antiword (if installed), otherwise fail with guidance.
        """
        try:
            result = subprocess.run(
                ["antiword", str(file_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise NotImplementedError(
                "Legacy .doc parsing requires antiword (open-source) "
                f"or conversion to .docx before ingestion: {file_path.name}"
            ) from exc
