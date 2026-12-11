"""Offline checks for the 10-question source evaluation."""

import unittest

from eval.questions import QUESTIONS, read_source
from rag.evaluate import answer_matches_source, normalize


class SourceCheckTests(unittest.TestCase):
    def test_ten_questions_are_grounded_in_their_files(self):
        self.assertEqual(len(QUESTIONS), 10)
        for item in QUESTIONS:
            source = normalize(read_source(item["source"]))
            phrase = normalize(item["phrase"])
            self.assertIn(phrase, source, item["question"])

    def test_answer_that_repeats_the_source_matches(self):
        for item in QUESTIONS:
            source = read_source(item["source"])
            self.assertTrue(
                answer_matches_source(item["phrase"], source),
                item["question"],
            )

    def test_wrong_answer_does_not_match(self):
        source = read_source("Microsoft.txt")
        wrong = "Microsoft bought GitHub for one dollar in 1999."
        self.assertFalse(answer_matches_source(wrong, source))

    def test_refusal_does_not_match(self):
        source = read_source("Microsoft.txt")
        refusal = (
            "I don't have enough information to answer that question "
            "based on the provided documents."
        )
        self.assertFalse(answer_matches_source(refusal, source))


if __name__ == "__main__":
    unittest.main()
