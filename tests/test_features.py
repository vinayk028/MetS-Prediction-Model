"""Run with:  python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

import helpers  # noqa: F401  puts src/ on the path
from mets import config as cfg
from mets.training import settings
from mets.training.data import load_data, make_splits
from mets.training.features import correlation_filter, search_subsets


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data()

    def test_no_patient_is_dropped(self):
        self.assertEqual(len(self.df), 39134)

    def test_splits_are_repeatable_and_balanced(self):
        y = self.df[cfg.TARGET]
        split = make_splits(y)
        self.assertTrue(split.equals(make_splits(y)))
        self.assertEqual(set(split), {"train", "val", "test"})
        rates = y.groupby(split).mean()
        self.assertLess(rates.max() - rates.min(), 0.001)

    def test_excluded_columns_exist(self):
        # A typo in config would silently let a diagnostic test into the screening model.
        for col in settings.GLUCOSE_AND_LIPID_TESTS:
            self.assertIn(col, self.df.columns)

    def test_filter_removes_noise_and_duplicates(self):
        rng = np.random.default_rng(0)
        y = pd.Series(rng.integers(0, 2, 5000))
        signal = y + rng.normal(size=5000)
        X = pd.DataFrame({"signal": signal, "copy": signal + rng.normal(scale=0.01, size=5000),
                          "noise": rng.normal(size=5000)})
        kept, duplicates, _ = correlation_filter(X, y)
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(duplicates), 1)
        self.assertNotIn("noise", kept)

    def test_ga_finds_known_answer_and_is_repeatable(self):
        answer = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1], dtype=bool)
        fitness = lambda mask: float((mask == answer).sum())
        first, score = search_subsets(10, fitness, seed=1)
        second, _ = search_subsets(10, fitness, seed=1)
        self.assertEqual(score, 10)
        self.assertTrue((first == answer).all() and (first == second).all())


if __name__ == "__main__":
    unittest.main()
