"""Text preprocessing with spaCy for resumes and job descriptions."""

from __future__ import annotations

import re
from typing import Iterable

import spacy
from spacy.language import Language

from .config import DEFAULT_SPACY_MODEL


class TextPreprocessor:
    """Performs cleaning, tokenization, stop-word removal, and lemmatization."""

    def __init__(self, model_name: str = DEFAULT_SPACY_MODEL) -> None:
        self.model_name = model_name
        self.nlp = self._load_spacy_model(model_name)

    @staticmethod
    def _load_spacy_model(model_name: str) -> Language:
        try:
            return spacy.load(model_name)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{model_name}' is not installed. Install with: python -m spacy download {model_name}"
            ) from exc

    @staticmethod
    def clean_text(text: str) -> str:
        """Lowercase and remove extra symbols while preserving useful delimiters."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9+.#/\s-]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def preprocess(self, text: str) -> dict[str, object]:
        """Return cleaned text, tokens, lemmas, and filtered lemma sequence."""
        cleaned = self.clean_text(text)
        doc = self.nlp(cleaned)

        tokens = [token.text for token in doc]
        lemmas = [token.lemma_ for token in doc]
        filtered_lemmas = [
            token.lemma_
            for token in doc
            if not token.is_stop and not token.is_punct and not token.is_space and token.lemma_.strip()
        ]

        return {
            "cleaned_text": cleaned,
            "tokens": tokens,
            "lemmas": lemmas,
            "filtered_lemmas": filtered_lemmas,
            "filtered_text": " ".join(filtered_lemmas),
            "doc": doc,
        }

    def preprocess_many(self, texts: Iterable[str]) -> list[dict[str, object]]:
        """Batch preprocessing helper."""
        return [self.preprocess(text) for text in texts]


PREPROCESSING_RATIONALE = {
    "lowercasing": "Reduces duplicate variants like 'Python' vs 'python'.",
    "punctuation_removal": "Removes noisy symbols common in resume formatting while retaining semantic tokens.",
    "tokenization": "Breaks long resume sections into machine-readable units.",
    "stopword_removal": "Removes common words to focus scoring on domain terms like skills and roles.",
    "lemmatization": "Normalizes inflections (e.g., 'developed' -> 'develop') for better matching.",
}
