"""Run with:  python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

from helpers import pgmpy_probabilities
from mets import config as cfg
from mets.training.data import load_data
from mets.model import to_range_codes
from mets.network import MISSING
from mets.training import settings
from mets.training.baselines import STRUCTURES, BaselineModel


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data().head(6000)
        cls.features = list(settings.BASELINE_BINS)
        cls.models = {name: BaselineModel(cls.df, cls.features, learn)
                      for name, learn in STRUCTURES.items()}

    def test_boundaries_go_to_the_higher_range(self):
        df = pd.DataFrame({cfg.SBP: [129.9, 130, np.nan]})
        self.assertEqual(to_range_codes(df, {cfg.SBP: [120, 130]})[cfg.SBP].tolist(), [1, 2, MISSING])

    def test_predictions_match_pgmpy(self):
        """Our batched inference must equal pgmpy's, with and without missing values."""
        sample = self.df.sample(12, random_state=0)[self.features].copy()
        sample.iloc[4:8, sample.columns.get_indexer(settings.BASELINE_OPTIONAL_INPUTS)] = np.nan
        rng = np.random.default_rng(0)
        sample.iloc[8:] = sample.iloc[8:].mask(rng.random((4, len(self.features))) < 0.5)
        for name, model in self.models.items():
            codes = to_range_codes(sample, model.bins)
            np.testing.assert_allclose(model.predict_proba(sample),
                                       pgmpy_probabilities(model.network, codes),
                                       atol=1e-8, err_msg=name)

    def test_every_patient_gets_a_probability(self):
        nothing_known = pd.DataFrame(index=[0])
        extreme = pd.DataFrame({f: [1e6] for f in self.features})
        for model in self.models.values():
            for data in (self.df, nothing_known, extreme):
                p = model.predict_proba(data)
                self.assertTrue(((p > 0) & (p < 1)).all())

    def test_parent_limit(self):
        for model in self.models.values():
            self.assertLessEqual(max(map(len, model.network.parents.values())), settings.MAX_PARENTS)


if __name__ == "__main__":
    unittest.main()
