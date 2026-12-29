"""Text processing helpers for PolicyFinder.

Everything in this module is intentionally simple and offline (no API
calls) so it can be unit-tested without credentials. Its main job is
turning raw policy text into a form that is easy to embed and easy to
match against exact keyword search.
"""
from __future__ import annotations

import re
from typing import Iterable, List

# Words that carry almost no meaning for matching ("stop words").
_STOP_WORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "am", "was", "were", "be", "been",
        "being", "to", "of", "in", "on", "at", "for", "and", "or", "but",
        "if", "then", "so", "as", "by", "with", "from", "it", "this",
        "that", "these", "those", "i", "you", "we", "they", "my", "our",
        "your", "his", "her", "their", "do", "does", "did", "has", "have",
        "had", "will", "would", "can", "could", "should", "not", "no",
        "what", "how", "when", "where", "which", "who", "about", "into",
    }
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def clean_text(text: str) -> str:
    """Normalise whitespace and collapse repeated characters.

    Keeps the text readable but removes irregular spacing that would
    otherwise hurt exact keyword matching.
    """
    if not isinstance(text, str):
        return ""
    # Collapse all whitespace runs into a single space.
    text = re.sub(r"\s+", " ", text)
    # Remove any stray control characters.
    text = "".join(ch for ch in text if ch >= " " or ch == "\t")
    return text.strip()


def tokenize(text: str) -> List[str]:
    """Split text into lowercase word tokens (alphanumeric only)."""
    if not isinstance(text, str):
        return []
    return _TOKEN_PATTERN.findall(text.lower())


def keyword_tokens(text: str) -> List[str]:
    """Return meaningful keyword tokens, dropping stop words.

    Used for exact keyword search so that querying "How long does a
    refund take" matches the word "refund" rather than the noise.
    """
    tokens = tokenize(text)
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


def build_search_text(fields: Iterable) -> str:
    """Combine several text fields into one string for embedding.

    This is what we send to the embedding model: title, category and
    content together give the model enough context to produce a good
    representation of the whole policy.
    """
    parts = [clean_text(field) for field in fields if field]
    return clean_text(" ".join(parts))


def make_policy_text(policy: dict) -> str:
    """Build the full searchable text for a policy dictionary."""
    return build_search_text(
        [
            policy.get("title", ""),
            policy.get("category", ""),
            policy.get("content", ""),
        ]
    )


def count_words(text: str) -> int:
    """Return the number of words in a string."""
    return len(tokenize(text))


def count_unique_terms(text: str) -> int:
    """Return the number of unique meaningful terms in a string."""
    return len(set(keyword_tokens(text)))


def excerpt(text: str, max_words: int = 120) -> str:
    """Return a short excerpt of the text, cut on a word boundary."""
    clean = clean_text(text)
    words = clean.split()
    if len(words) <= max_words:
        return clean
    truncated = words[:max_words]
    return " ".join(truncated).rstrip() + " ..."


def highlight_terms(text: str, terms: Iterable[str]) -> List[str]:
    """Return the query terms that appear in the text.

    Useful for showing the user *which* keywords an exact search hit.
    """
    wanted = {t.lower() for t in terms if t}
    tokens = set(tokenize(text))
    return sorted(wanted & tokens)
