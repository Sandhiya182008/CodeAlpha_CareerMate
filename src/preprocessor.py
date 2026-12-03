"""NLTK text preprocessing utilities for CareerMate.

This module cleans, tokenizes, removes stopwords from, and lemmatizes text
so that FAQ questions and user queries are normalized consistently before
TF-IDF vectorization and cosine similarity matching.
"""

import re
from typing import FrozenSet, List, Optional, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Mapping of NLTK data paths (used by nltk.data.find) to download package names.
# Checking local paths first prevents repeated unnecessary downloads.
_REQUIRED_NLTK_RESOURCES = (
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
)

# Domain-specific career and technical terms preserved without lemmatization
# or stopword removal (e.g., prevents WordNet from turning "ats" into "at").
_PROTECTED_DOMAIN_TERMS: FrozenSet[str] = frozenset(
    {
        "ats",
        "ai",
        "hr",
        "cv",
        "ml",
        "cgpa",
        "sql",
        "api",
        "dsa",
        "oop",
        "dbms",
        "os",
        "cs",
        "pdf",
        "gpa",
    }
)

# Module-level cache so resources and helper objects are initialized only once.
_RESOURCES_READY: bool = False
_STOP_WORDS: Optional[Set[str]] = None
_LEMMATIZER: Optional[WordNetLemmatizer] = None


def ensure_nltk_resources() -> None:
    """Verify required NLTK datasets are available, downloading only missing ones."""
    global _RESOURCES_READY

    if _RESOURCES_READY:
        return

    for resource_path, package_name in _REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)

    _RESOURCES_READY = True


def _get_stop_words() -> Set[str]:
    """Return a cached set of English stopwords."""
    global _STOP_WORDS

    if _STOP_WORDS is None:
        ensure_nltk_resources()
        _STOP_WORDS = set(stopwords.words("english"))

    return _STOP_WORDS


def _get_lemmatizer() -> WordNetLemmatizer:
    """Return a cached WordNetLemmatizer instance."""
    global _LEMMATIZER

    if _LEMMATIZER is None:
        ensure_nltk_resources()
        _LEMMATIZER = WordNetLemmatizer()

    return _LEMMATIZER


def clean_text(text: object, lowercase: bool = True) -> str:
    """Validate and strip punctuation and extra whitespace from text.

    Args:
        text: Raw input value (expected to be a string).
        lowercase: Whether to convert text to lowercase. Defaults to True.

    Returns:
        A cleaned string, or an empty string for invalid/empty inputs.
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    if not cleaned:
        return ""

    if lowercase:
        cleaned = cleaned.lower()

    # Replace punctuation and special symbols with spaces so hyphenated words
    # (e.g., "ats-friendly", "one-page") split cleanly instead of merging.
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned)

    # Collapse consecutive spaces, tabs, or newlines into a single space.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def preprocess_tokens(text: object) -> List[str]:
    """Convert raw text into a list of normalized, lemmatized tokens.

    Steps:
        1. Safely validate and remove punctuation/extra spaces while keeping case
           so uppercase "IT" can be distinguished from the pronoun "it".
        2. Tokenize text into individual words using NLTK.
        3. Preserve protected domain terms and uppercase "IT" as-is (lowercased).
        4. Remove common English stopwords and lemmatize remaining tokens.

    Args:
        text: Raw user query or FAQ question.

    Returns:
        A list of cleaned, lemmatized tokens. Returns [] for empty/invalid input.
    """
    cleaned = clean_text(text, lowercase=False)
    if not cleaned:
        return []

    stop_words = _get_stop_words()
    lemmatizer = _get_lemmatizer()

    tokens = word_tokenize(cleaned)

    processed_tokens: List[str] = []
    for raw_token in tokens:
        # Preserve exact uppercase "IT" (Information Technology) before lowercasing.
        is_uppercase_it = raw_token == "IT"
        token = raw_token.lower()

        if is_uppercase_it or token in _PROTECTED_DOMAIN_TERMS:
            processed_tokens.append(token)
            continue

        if token in stop_words:
            continue

        # Lemmatize verb forms (e.g., "preparing" -> "prepare") and then
        # noun forms (e.g., "placements" -> "placement") for consistent matching.
        lemma = lemmatizer.lemmatize(token, pos="v")
        lemma = lemmatizer.lemmatize(lemma, pos="n")

        if lemma and lemma not in stop_words:
            processed_tokens.append(lemma)

    return processed_tokens


def preprocess_text(text: object) -> str:
    """Preprocess raw text and return a space-joined string for TF-IDF vectorization.

    Args:
        text: Raw user query or FAQ question.

    Returns:
        A normalized, space-separated string of lemmatized keywords,
        or "" if the input is invalid, empty, or contains only stopwords.
    """
    tokens = preprocess_tokens(text)
    return " ".join(tokens)
