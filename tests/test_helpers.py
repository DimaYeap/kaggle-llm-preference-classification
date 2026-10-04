import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eda import head_to_head, model_statistics
from tfidf_baseline import build_target, parse_text_cell, text_len_words


class BaselineHelperTests(unittest.TestCase):
    def test_parse_text_cell_flattens_json_lists(self):
        self.assertEqual(parse_text_cell('["hello", "world"]'), "hello world")
        self.assertEqual(parse_text_cell("plain text"), "plain text")
        self.assertEqual(parse_text_cell(np.nan), "")

    def test_build_target_maps_one_hot_columns(self):
        frame = pd.DataFrame(
            {
                "winner_model_a": [1, 0, 0],
                "winner_model_b": [0, 1, 0],
                "winner_tie": [0, 0, 1],
            }
        )
        np.testing.assert_array_equal(build_target(frame), np.array([0, 1, 2]))

    def test_word_count(self):
        self.assertEqual(text_len_words("one two three"), 3)


class EdaTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "model_a": ["alpha", "beta", "alpha", "gamma"],
                "model_b": ["beta", "alpha", "gamma", "alpha"],
                "winner_model_a": [1, 0, 0, 0],
                "winner_model_b": [0, 1, 0, 1],
                "winner_tie": [0, 0, 1, 0],
            }
        )

    def test_statistics_and_head_to_head_shapes(self):
        stats = model_statistics(self.frame, top_n=3)
        self.assertEqual(set(stats["model"]), {"alpha", "beta", "gamma"})
        matrix = head_to_head(self.frame, stats["model"].tolist())
        self.assertEqual(matrix.shape, (3, 3))
        self.assertTrue(np.isnan(np.diag(matrix)).all())


if __name__ == "__main__":
    unittest.main()
