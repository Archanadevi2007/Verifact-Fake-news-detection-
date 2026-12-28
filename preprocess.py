"""Lightweight, offline regex-based text preprocessing utilities.

Designed with zero external corpus or NLTK downloads so the entire
VeriFact pipeline stays fast, deterministic, and under a few megabytes.
"""

from __future__ import annotations

import math
import re
from typing import Iterable

# Built-in compact set of common English stopwords (offline replacement for NLTK).
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "could", "couldn", "did", "didn", "do", "does", "doesn", "doing",
        "don", "down", "during", "each", "few", "for", "from", "further",
        "had", "hadn", "has", "hasn", "have", "haven", "having", "he", "her",
        "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
        "in", "into", "is", "isn", "it", "its", "itself", "just", "ll", "m",
        "ma", "me", "might", "mightn", "more", "most", "must", "mustn", "my",
        "myself", "needn", "no", "nor", "not", "now", "o", "of", "off", "on",
        "once", "only", "or", "other", "our", "ours", "ourselves", "out",
        "over", "own", "re", "s", "same", "shan", "she", "should", "shouldn",
        "so", "some", "such", "t", "than", "that", "the", "their", "theirs",
        "them", "themselves", "then", "there", "these", "they", "this",
        "those", "through", "to", "too", "under", "until", "up", "ve", "very",
        "was", "wasn", "we", "were", "weren", "what", "when", "where", "which",
        "while", "who", "whom", "why", "will", "with", "won", "would",
        "wouldn", "y", "you", "your", "yours", "yourself", "yourselves",
    }
)

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_ENTITY_RE = re.compile(r"&[a-zA-Z0-9#]+;")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]+")
_MULTISPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\b\w+(?:'\w+)?\b")


def clean_text(text: str | None, stopwords: Iterable[str] = STOPWORDS) -> str:
    """Normalize and clean raw news text using regex rules only.

    Steps:
    1. Lowercase
    2. Strip HTML tags, HTML entities, URLs, and email addresses
    3. Remove punctuation, numbers, and symbols
    4. Remove extra whitespace and common English stopwords
    """
    if not text or not isinstance(text, str):
        return ""

    stop = stopwords if isinstance(stopwords, (set, frozenset)) else frozenset(stopwords)

    cleaned = text.lower()
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _HTML_ENTITY_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    tokens = [tok for tok in cleaned.split(" ") if len(tok) > 1 and tok not in stop]
    return " ".join(tokens)


def combine_title_and_text(title: str | None, text: str | None) -> str:
    """Combine optional article headline and body into a single text string."""
    safe_title = (title or "").strip()
    safe_text = (text or "").strip()
    if safe_title and safe_text:
        return f"{safe_title}. {safe_text}"
    return safe_title or safe_text


def compute_reading_stats(title: str | None, text: str | None, wpm: int = 200) -> tuple[int, int]:
    """Return (word_count, read_time_sec) for raw combined article text."""
    combined = combine_title_and_text(title, text)
    words = _WORD_RE.findall(combined)
    word_count = len(words)
    if word_count == 0:
        return 0, 0
    read_time_sec = max(1, math.ceil((word_count / wpm) * 60))
    return word_count, read_time_sec
