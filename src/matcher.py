"""TF-IDF and cosine similarity FAQ matching engine for CareerMate.

This module loads the career and placement FAQ dataset, indexes canonical
questions and alternative phrasings with scikit-learn's TfidfVectorizer, and
matches user queries using cosine similarity with a confidence threshold.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessor import clean_text, preprocess_text, preprocess_tokens

DEFAULT_FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"
DEFAULT_SIMILARITY_THRESHOLD = 0.20
DEFAULT_MIN_VOCAB_COVERAGE = 0.55
DEFAULT_FALLBACK_MESSAGE = (
    "I couldn't find a confident answer for that question. Please try "
    "rephrasing it or ask about placement preparation, internships, resume "
    "building, interview preparation, or technical and career skills."
)

# Exact-message conversational intents handled before TF-IDF FAQ matching.
# Each entry maps normalized full-message phrases to a friendly response.
_CONVERSATIONAL_INTENTS = (
    (
        frozenset(
            {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
        ),
        (
            "Hello! I'm CareerMate, your Career & Placement Assistant. How can I "
            "help you today? You can ask me about placement preparation, "
            "internships, resume building, interviews, or career skills."
        ),
    ),
    (
        frozenset({"thanks", "thank you"}),
        (
            "You're welcome! Let me know if you have any more questions about "
            "placements, internships, resumes, or interviews."
        ),
    ),
    (
        frozenset({"bye", "goodbye"}),
        (
            "Goodbye! Best of luck with your placement and career preparation—"
            "feel free to come back anytime."
        ),
    ),
    (
        frozenset({"what can you do", "what can i ask you"}),
        (
            "I can help answer your questions across five career topics: "
            "Placement Preparation, Internships, Resume Building, Interview "
            "Preparation, and Technical & Career Skills. Try asking something like "
            "'How do I make my resume ATS-friendly?' or 'How do I prepare for "
            "technical interviews?'"
        ),
    ),
)

# Generic single words that lack enough career-topic signal on their own
# and would otherwise match an arbitrary FAQ (e.g., "best" -> "best resume format").
_GENERIC_SINGLE_WORDS = frozenset(
    {
        "add",
        "ask",
        "avoid",
        "begin",
        "best",
        "better",
        "check",
        "choose",
        "clear",
        "come",
        "common",
        "commonly",
        "deal",
        "decide",
        "different",
        "early",
        "effective",
        "effectively",
        "end",
        "enough",
        "essential",
        "every",
        "explain",
        "find",
        "first",
        "follow",
        "full",
        "get",
        "give",
        "good",
        "handle",
        "help",
        "high",
        "important",
        "improve",
        "include",
        "keep",
        "kind",
        "know",
        "leave",
        "like",
        "look",
        "low",
        "make",
        "many",
        "match",
        "matter",
        "much",
        "necessary",
        "need",
        "never",
        "new",
        "often",
        "one",
        "part",
        "pick",
        "put",
        "question",
        "real",
        "really",
        "recommend",
        "require",
        "right",
        "say",
        "several",
        "short",
        "show",
        "smart",
        "spend",
        "stand",
        "start",
        "stay",
        "strong",
        "take",
        "talk",
        "tell",
        "thing",
        "thoughtful",
        "time",
        "tip",
        "use",
        "usually",
        "valuable",
        "value",
        "wait",
        "way",
        "well",
        "without",
        "work",
        "worth",
        "write",
    }
)

_REQUIRED_FAQ_FIELDS = (
    "id",
    "category",
    "question",
    "alternative_questions",
    "answer",
)


def load_faqs(faq_path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """Load and validate FAQ records from a JSON file.

    Args:
        faq_path: Optional path to the FAQ JSON file. Defaults to
            ``data/faqs.json`` resolved relative to this module.

    Returns:
        A validated list of FAQ dictionaries.

    Raises:
        FileNotFoundError: If the FAQ dataset file does not exist.
        ValueError: If the JSON syntax, structure, or required fields are invalid.
    """
    path = Path(faq_path) if faq_path is not None else DEFAULT_FAQ_PATH

    if not path.is_file():
        raise FileNotFoundError(f"FAQ dataset file not found: {path}")

    try:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in FAQ dataset '{path}': {exc}") from exc

    if not isinstance(raw_data, list) or not raw_data:
        raise ValueError("FAQ dataset must be a non-empty JSON list of FAQ objects.")

    validated_faqs: List[Dict[str, Any]] = []
    seen_ids = set()

    for index, record in enumerate(raw_data):
        if not isinstance(record, dict):
            raise ValueError(f"FAQ record at index {index} must be a JSON object.")

        missing_fields = [field for field in _REQUIRED_FAQ_FIELDS if field not in record]
        if missing_fields:
            raise ValueError(
                f"FAQ record at index {index} is missing required fields: {missing_fields}"
            )

        for text_field in ("id", "category", "question", "answer"):
            value = record[text_field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"FAQ record at index {index} has invalid or empty '{text_field}'."
                )

        faq_id = record["id"].strip()
        if faq_id in seen_ids:
            raise ValueError(f"Duplicate FAQ id found: '{faq_id}'.")
        seen_ids.add(faq_id)

        alternatives = record["alternative_questions"]
        if not isinstance(alternatives, list) or any(
            not isinstance(item, str) or not item.strip() for item in alternatives
        ):
            raise ValueError(
                f"FAQ record '{faq_id}' must have a list of non-empty strings for "
                "'alternative_questions'."
            )

        validated_faqs.append(record)

    return validated_faqs


def _validate_unit_interval(value: object, name: str) -> float:
    """Validate that a configuration parameter is a float in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between 0.0 and 1.0.")
    numeric = float(value)
    if not (0.0 <= numeric <= 1.0):
        raise ValueError(f"{name} must be a number between 0.0 and 1.0.")
    return numeric


class FAQMatcher:
    """Matches user questions to CareerMate FAQs using TF-IDF and cosine similarity."""

    def __init__(
        self,
        faq_path: Optional[Union[str, Path]] = None,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        fallback_message: str = DEFAULT_FALLBACK_MESSAGE,
        min_vocab_coverage: float = DEFAULT_MIN_VOCAB_COVERAGE,
    ) -> None:
        """Initialize the matcher, preprocess all FAQ phrasings, and fit TF-IDF.

        Args:
            faq_path: Optional path to the FAQ JSON dataset.
            threshold: Minimum cosine similarity score (0.0 to 1.0) required
                to accept a match. Defaults to 0.20.
            fallback_message: Response returned when no FAQ meets the threshold.
            min_vocab_coverage: Minimum fraction (0.0 to 1.0) of preprocessed
                query tokens that must exist in the TF-IDF vocabulary. Defaults
                to 0.55 to prevent out-of-vocabulary queries from inflating
                similarity on a single generic word.

        Raises:
            ValueError: If threshold/coverage is out of range or FAQ data is invalid.
        """
        self.threshold = _validate_unit_interval(threshold, "Similarity threshold")
        self.min_vocab_coverage = _validate_unit_interval(
            min_vocab_coverage, "Minimum vocabulary coverage"
        )

        self.faq_path = Path(faq_path) if faq_path is not None else DEFAULT_FAQ_PATH
        self.fallback_message = fallback_message

        self.faqs: List[Dict[str, Any]] = load_faqs(self.faq_path)
        self.phrasings: List[str] = []
        self.phrasing_to_faq_index: List[int] = []

        self.vectorizer = TfidfVectorizer(
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.faq_matrix = self._build_index()

    def _build_index(self):
        """Preprocess canonical and alternative FAQ questions and fit the TF-IDF matrix."""
        self.phrasings = []
        self.phrasing_to_faq_index = []

        for faq_index, faq in enumerate(self.faqs):
            candidate_questions = [faq["question"], *faq["alternative_questions"]]
            for raw_question in candidate_questions:
                processed = preprocess_text(raw_question)
                if processed:
                    self.phrasings.append(processed)
                    self.phrasing_to_faq_index.append(faq_index)

        if not self.phrasings:
            raise ValueError(
                "No searchable FAQ phrasings remained after text preprocessing."
            )

        return self.vectorizer.fit_transform(self.phrasings)

    def _fallback_result(self, score: float = 0.0) -> Dict[str, Any]:
        """Build a standardized low-confidence or invalid-input response."""
        return {
            "matched": False,
            "faq": None,
            "score": float(score),
            "response": self.fallback_message,
        }

    @staticmethod
    def _match_conversational_intent(query: object) -> Optional[str]:
        """Return a friendly reply only when the entire message matches a known intent."""
        normalized = clean_text(query)
        if not normalized:
            return None

        for phrases, response in _CONVERSATIONAL_INTENTS:
            if normalized in phrases:
                return response

        return None

    @staticmethod
    def _is_numeric_token(token: str) -> bool:
        """Return True for numeric-only or alphanumeric tokens containing digits."""
        return any(char.isdigit() for char in token)

    def _filter_non_numeric_tokens(self, tokens: List[str]) -> List[str]:
        """Exclude numeric-only and alphanumeric tokens (e.g., 2026, 7.5, 2nd)."""
        return [token for token in tokens if not self._is_numeric_token(token)]

    def calculate_vocab_coverage(self, tokens: List[str]) -> float:
        """Return the fraction of non-numeric tokens present in TF-IDF vocabulary."""
        non_numeric_tokens = self._filter_non_numeric_tokens(tokens)
        if not non_numeric_tokens:
            return 0.0

        vocabulary = self.vectorizer.vocabulary_
        known_tokens = sum(1 for token in non_numeric_tokens if token in vocabulary)
        return known_tokens / len(non_numeric_tokens)

    def match(self, query: object) -> Dict[str, Any]:
        """Find a conversational reply or the most similar FAQ for a user query.

        Args:
            query: Raw user question (non-string or empty inputs return fallback).

        Returns:
            A dictionary with keys:
                - ``matched`` (bool): True if an intent or FAQ match succeeded.
                - ``faq`` (dict or None): The matched FAQ record, or None.
                - ``score`` (float): Cosine similarity score (1.0 for exact intent).
                - ``response`` (str): The FAQ answer, intent reply, or fallback.
        """
        intent_response = self._match_conversational_intent(query)
        if intent_response is not None:
            return {
                "matched": True,
                "faq": None,
                "score": 1.0,
                "response": intent_response,
            }

        tokens = preprocess_tokens(query)
        meaningful_tokens = self._filter_non_numeric_tokens(tokens)
        if not meaningful_tokens:
            return self._fallback_result(score=0.0)

        if (
            len(meaningful_tokens) == 1
            and meaningful_tokens[0] in _GENERIC_SINGLE_WORDS
        ):
            return self._fallback_result(score=0.0)

        if self.calculate_vocab_coverage(meaningful_tokens) < self.min_vocab_coverage:
            return self._fallback_result(score=0.0)

        processed_query = " ".join(meaningful_tokens)
        query_vector = self.vectorizer.transform([processed_query])
        similarities = cosine_similarity(query_vector, self.faq_matrix).flatten()

        # Keep the highest phrasing similarity score for each parent FAQ record.
        faq_scores = [0.0] * len(self.faqs)
        for phrasing_idx, similarity in enumerate(similarities):
            parent_idx = self.phrasing_to_faq_index[phrasing_idx]
            score = max(0.0, min(1.0, float(similarity)))
            if score > faq_scores[parent_idx]:
                faq_scores[parent_idx] = score

        best_faq_idx = max(range(len(faq_scores)), key=lambda idx: faq_scores[idx])
        best_score = float(faq_scores[best_faq_idx])

        if best_score < self.threshold:
            return self._fallback_result(score=best_score)

        matched_faq = dict(self.faqs[best_faq_idx])
        return {
            "matched": True,
            "faq": matched_faq,
            "score": best_score,
            "response": matched_faq["answer"],
        }
