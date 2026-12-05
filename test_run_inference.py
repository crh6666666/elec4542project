"""Checks for answer extraction and sample loading (no model required)."""

import tempfile
import unittest
from pathlib import Path

from run_inference import ROOT, extract_answer, load_samples, resolve_image


class ExtractionTests(unittest.TestCase):
    def test_extraction_rule(self):
        cases = [
            ("Yes\n", "Yes"),
            ("Answer: 2014.", "2014"),
            ("Final answer: 95", "95"),
            ("**Unfavorable**", "Unfavorable"),
            ("`49`", "49"),
            ("<think>\n\n</think>\n\n49", "49"),
            ("6\nBecause six points are below 40.", "6"),
            ("3.5", "3.5"),
            ("", None),
            ("   \n  ", None),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(extract_answer(raw), expected)


class SampleTests(unittest.TestCase):
    def test_labels_are_not_passed_to_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "s.jsonl"
            path.write_text('{"id":"a","image_path":"x.png","query":"q?","label":["1"]}\n')
            samples = load_samples(path)
        self.assertEqual(samples, [{"id": "a", "image_path": "x.png", "query": "q?"}])

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "s.jsonl"
            row = '{"id":"a","image_path":"x.png","query":"q?"}\n'
            path.write_text(row + row)
            with self.assertRaises(ValueError):
                load_samples(path)

    def test_practice_image_paths_resolve(self):
        for sample in load_samples(ROOT / "data/chartqa/samples/train_first10.jsonl"):
            self.assertTrue(resolve_image(sample["image_path"]).is_file(), sample["image_path"])
        self.assertEqual(resolve_image("data\\chartqa\\images\\train\\10095.png"),
                         ROOT / "data" / "chartqa" / "images" / "train" / "10095.png")


if __name__ == "__main__":
    unittest.main()
