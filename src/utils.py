"""Utility helpers used across modules."""

from __future__ import annotations

import re
from datetime import date
from typing import Iterable


def safe_lower(value: str | None) -> str:
    """Return lowercase text safely."""
    return (value or "").strip().lower()


def clean_whitespace(text: str) -> str:
    """Normalize repeated whitespace/newlines."""
    return re.sub(r"\s+", " ", text or "").strip()


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    """Deduplicate while preserving original order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in values:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def parse_year(value: str) -> int | None:
    """Extract a 4-digit year from text."""
    match = re.search(r"(19\d{2}|20\d{2})", value or "")
    return int(match.group(1)) if match else None


def current_year() -> int:
    """Current year as int."""
    return date.today().year
