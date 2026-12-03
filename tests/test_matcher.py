"""Automated unit tests for CareerMate preprocessor and FAQ matching engine."""

import unittest

from src.matcher import DEFAULT_FALLBACK_MESSAGE, FAQMatcher
from src.preprocessor import clean_text, preprocess_text


class TestPreprocessor(unittest.TestCase):
    """Unit tests for NLTK text preprocessing functions."""

    def test_standard_question_preprocessing(self) -> None:
        result = preprocess_text("When should I start preparing for campus placements?")
        self.assertEqual(result, "start prepare campus placement")

    def test_punctuation_and_whitespace_handling(self) -> None:
        raw = "  Tips   for   cracking   IT\ninterviews!!  "
        self.assertEqual(clean_text(raw), "tips for cracking it interviews")
        self.assertEqual(preprocess_text(raw), "tip crack it interview")

    def test_ats_acronym_preservation(self) -> None:
        result = preprocess_text("How do I make my resume ATS-friendly?!")
        self.assertEqual(result, "make resume ats friendly")

    def test_uppercase_it_preservation(self) -> None:
        result = preprocess_text("How can I prepare for IT placements?")
        self.assertEqual(result, "prepare it placement")

    def test_lowercase_it_stopword_removal(self) -> None:
        self.assertEqual(preprocess_text("It helps in IT placements"), "help it placement")
        self.assertEqual(preprocess_text("How do I do it?"), "")

    def test_empty_string(self) -> None:
        self.assertEqual(preprocess_text(""), "")

    def test_none_input(self) -> None:
        self.assertEqual(preprocess_text(None), "")

    def test_stopword_only_input(self) -> None:
        self.assertEqual(preprocess_text("What is it and why are they here?"), "")


class TestFAQMatcher(unittest.TestCase):
    """Unit tests for TF-IDF and cosine similarity FAQ matching."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.matcher = FAQMatcher()

    def _assert_result_schema(self, result: dict) -> None:
        self.assertEqual(set(result.keys()), {"matched", "faq", "score", "response"})
        self.assertIsInstance(result["matched"], bool)
        self.assertIsInstance(result["score"], float)
        self.assertGreaterEqual(result["score"], 0.0)
        self.assertLessEqual(result["score"], 1.0)
        self.assertIsInstance(result["response"], str)

    def test_default_dataset_loads_35_faqs_and_175_phrasings(self) -> None:
        self.assertEqual(len(self.matcher.faqs), 35)
        self.assertEqual(len(self.matcher.phrasings), 175)
        self.assertEqual(len(self.matcher.phrasing_to_faq_index), 175)

    def test_exact_faq_question_matches_correctly(self) -> None:
        result = self.matcher.match("When should I start preparing for campus placements?")
        self._assert_result_schema(result)
        self.assertTrue(result["matched"])
        self.assertIsNotNone(result["faq"])
        self.assertEqual(result["faq"]["id"], "pp-01")
        self.assertEqual(result["response"], result["faq"]["answer"])
        self.assertAlmostEqual(result["score"], 1.0, places=4)

    def test_alternative_question_matches_correctly(self) -> None:
        result = self.matcher.match(
            "How do I format my resume for Applicant Tracking Systems?"
        )
        self._assert_result_schema(result)
        self.assertTrue(result["matched"])
        self.assertIsNotNone(result["faq"])
        self.assertEqual(result["faq"]["id"], "res-03")
        self.assertEqual(result["response"], result["faq"]["answer"])

    def test_paraphrased_question_matches_correctly(self) -> None:
        result = self.matcher.match(
            "How do I write good bullet points for my college projects on a resume?"
        )
        self._assert_result_schema(result)
        self.assertTrue(result["matched"])
        self.assertIsNotNone(result["faq"])
        self.assertEqual(result["faq"]["id"], "res-04")
        self.assertGreaterEqual(result["score"], self.matcher.threshold)

    def test_empty_string_returns_fallback(self) -> None:
        result = self.matcher.match("")
        self._assert_result_schema(result)
        self.assertFalse(result["matched"])
        self.assertIsNone(result["faq"])
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)

    def test_whitespace_only_input_returns_fallback(self) -> None:
        result = self.matcher.match("   \t\n  ")
        self._assert_result_schema(result)
        self.assertFalse(result["matched"])
        self.assertIsNone(result["faq"])
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)

    def test_none_input_returns_fallback(self) -> None:
        result = self.matcher.match(None)
        self._assert_result_schema(result)
        self.assertFalse(result["matched"])
        self.assertIsNone(result["faq"])
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)

    def test_stopword_only_input_returns_fallback(self) -> None:
        result = self.matcher.match("How do I do it?")
        self._assert_result_schema(result)
        self.assertFalse(result["matched"])
        self.assertIsNone(result["faq"])
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)

    def test_unrelated_question_returns_fallback(self) -> None:
        result = self.matcher.match("What is the weather forecast for tomorrow in Tokyo?")
        self._assert_result_schema(result)
        self.assertFalse(result["matched"])
        self.assertIsNone(result["faq"])
        self.assertLess(result["score"], self.matcher.threshold)
        self.assertEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)

    def test_result_contains_expected_keys_and_valid_score(self) -> None:
        for query in (
            "How do I make my resume ATS-friendly?",
            "What is the STAR method?",
            "unrelated random topic xyz",
            "",
        ):
            result = self.matcher.match(query)
            self._assert_result_schema(result)

    def test_invalid_similarity_thresholds_are_rejected(self) -> None:
        for invalid_threshold in (-0.1, 1.01, "0.2"):
            with self.subTest(threshold=invalid_threshold):
                with self.assertRaises(ValueError):
                    FAQMatcher(threshold=invalid_threshold)

    def _assert_conversational_intent(self, phrase: str, expected_substring: str) -> None:
        result = self.matcher.match(phrase)
        self._assert_result_schema(result)
        self.assertTrue(result["matched"])
        self.assertIsNone(result["faq"])
        self.assertEqual(result["score"], 1.0)
        self.assertNotEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)
        self.assertIn(expected_substring, result["response"].lower())

    def test_greetings_return_friendly_intent_response(self) -> None:
        for greeting in (
            "Hi",
            "Hello",
            "Hey",
            "Good morning",
            "Good afternoon",
            "Good evening",
            "  hi! ",
            "Good Morning!",
        ):
            with self.subTest(greeting=greeting):
                self._assert_conversational_intent(greeting, "careermate")

    def test_thanks_return_friendly_intent_response(self) -> None:
        for phrase in ("Thanks", "Thank you", "Thank you!"):
            with self.subTest(phrase=phrase):
                self._assert_conversational_intent(phrase, "welcome")

    def test_farewells_return_friendly_intent_response(self) -> None:
        for phrase in ("Bye", "Goodbye", "Goodbye!"):
            with self.subTest(phrase=phrase):
                self._assert_conversational_intent(phrase, "goodbye")

    def test_help_requests_return_friendly_intent_response(self) -> None:
        for phrase in ("What can you do?", "What can I ask you?"):
            with self.subTest(phrase=phrase):
                self._assert_conversational_intent(phrase, "placement preparation")

    def test_mixed_greeting_and_faq_reaches_faq_matcher(self) -> None:
        cases = (
            ("Hi, how do I prepare for placements?", "pp-01"),
            ("Hello! How do I make my resume ATS-friendly?", "res-03"),
            ("Thanks, how do I prepare for technical interviews?", "iv-03"),
        )
        for query, expected_id in cases:
            with self.subTest(query=query):
                result = self.matcher.match(query)
                self._assert_result_schema(result)
                self.assertTrue(result["matched"])
                self.assertIsNotNone(result["faq"])
                self.assertEqual(result["faq"]["id"], expected_id)
                self.assertEqual(result["response"], result["faq"]["answer"])

    def test_low_vocab_coverage_unrelated_queries_return_fallback(self) -> None:
        for query in (
            "Who won the football match last night?",
            "What is the best gaming laptop under 1000 dollars?",
            "How should a beginner learn to cook pasta?",
            "xyzzy plugh qwerty",
        ):
            with self.subTest(query=query):
                result = self.matcher.match(query)
                self._assert_result_schema(result)
                self.assertFalse(result["matched"])
                self.assertIsNone(result["faq"])
                self.assertEqual(result["score"], 0.0)
                self.assertEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)

    def test_calculate_vocab_coverage_handles_empty_and_partial_tokens(self) -> None:
        self.assertEqual(self.matcher.calculate_vocab_coverage([]), 0.0)
        self.assertEqual(self.matcher.calculate_vocab_coverage(["resume", "ats"]), 1.0)
        self.assertAlmostEqual(
            self.matcher.calculate_vocab_coverage(["football", "match", "last", "night"]),
            0.25,
        )

    def test_invalid_min_vocab_coverage_is_rejected(self) -> None:
        for invalid_cov in (-0.1, 1.1, True, "0.5"):
            with self.subTest(min_vocab_coverage=invalid_cov):
                with self.assertRaises(ValueError):
                    FAQMatcher(min_vocab_coverage=invalid_cov)

    def test_numeric_tokens_excluded_from_vocab_coverage(self) -> None:
        self.assertEqual(
            self.matcher.calculate_vocab_coverage(["2026", "7", "5", "2nd"]), 0.0
        )
        self.assertEqual(
            self.matcher.calculate_vocab_coverage(["resume", "2026", "2nd"]), 1.0
        )

    def test_pure_numeric_query_returns_fallback(self) -> None:
        result = self.matcher.match("123456 7890 42 2026")
        self._assert_result_schema(result)
        self.assertFalse(result["matched"])
        self.assertIsNone(result["faq"])
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)

    def test_valid_career_query_with_numbers_matches_relevant_faq(self) -> None:
        result = self.matcher.match(
            "Should a 2nd year student with 7.5 CGPA apply for 2026 summer internships?"
        )
        self._assert_result_schema(result)
        self.assertTrue(result["matched"])
        self.assertIsNotNone(result["faq"])
        self.assertIn(result["faq"]["category"], ("Placement Preparation", "Internships"))

    def test_generic_single_word_queries_return_fallback(self) -> None:
        for word in ("best", "good", "help", "question"):
            with self.subTest(word=word):
                result = self.matcher.match(word)
                self._assert_result_schema(result)
                self.assertFalse(result["matched"])
                self.assertIsNone(result["faq"])
                self.assertEqual(result["score"], 0.0)
                self.assertEqual(result["response"], DEFAULT_FALLBACK_MESSAGE)

    def test_useful_single_word_career_queries_still_match(self) -> None:
        cases = (
            ("resume", "Resume Building"),
            ("internship", "Internships"),
        )
        for word, expected_category in cases:
            with self.subTest(word=word):
                result = self.matcher.match(word)
                self._assert_result_schema(result)
                self.assertTrue(result["matched"])
                self.assertIsNotNone(result["faq"])
                self.assertEqual(result["faq"]["category"], expected_category)


if __name__ == "__main__":
    unittest.main()
