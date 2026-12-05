"""Regression checks for numeric tolerance and ID-based evaluation."""

import tempfile
import unittest
from pathlib import Path

from score_chartqa import evaluate, is_correct, read_records


class ScoringTests(unittest.TestCase):
    def test_answer_rules(self):
        cases = [
            ("95", "100", True), ("105", "100", True),
            ("94.999", "100", False), ("105.001", "100", False),
            ("0", "0", True), ("0.0", "0", True), ("0.1", "0", False),
            ("-105", "-100", True), ("-106", "-100", False),
            ("0.21", "0.2", True), ("0.21001", "0.2", False),
            ("50%", "0.5", True), ("50", "0.5", False),
            ("1,000", "1000", True), ("1,2", "12", False),
            (" Yes \n", "yes", True), (" dark   blue ", "Dark blue", True),
            ("No", "Yes", False), ("", "Yes", False),
            (None, "6", False), ("NaN", "6", False), ("Infinity", "6", False),
            ("The answer is 6", "6", False), ("[63, 26]", "[63, 26]", True),
            ("yes", ["Yes", "True"], True),
        ]
        for prediction, reference, expected in cases:
            with self.subTest(prediction=prediction, reference=reference):
                self.assertEqual(is_correct(prediction, reference), expected)

    def test_id_alignment_and_missing_answer(self):
        refs = {"a": {"label": "Yes"}, "b": {"label": "100"}, "c": {"label": "0"}}
        predictions = {"b": {"prediction": "95"}, "a": {"prediction": "yes"}}
        result = evaluate(refs, predictions)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["missing_predictions"], 1)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)

    def test_unknown_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate({"a": {"label": "1"}}, {"other": {"prediction": "1"}})

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text('{"id":"a"}\n{"id":"a"}\n')
            with self.assertRaises(ValueError):
                read_records(path)

    def test_empty_references_rejected(self):
        with self.assertRaises(ValueError):
            evaluate({}, {})


if __name__ == "__main__":
    unittest.main()
