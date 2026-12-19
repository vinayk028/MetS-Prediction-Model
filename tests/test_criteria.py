"""Run with:  python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from helpers import pgmpy_probabilities
from mets import config as cfg
from mets.criteria import (BP_CRITERION, GLUCOSE_CRITERION, HDL_CRITERION, TG_CRITERION,
                           WAIST_CRITERION, evaluate_criteria, has_mets)
from mets.model import CriteriaModel, encode_patients
from mets.network import MISSING
from mets.training import settings
from mets.training.cutoffs import learn_cutoffs
from mets.training.data import complete_rows, hide_labs, load_split
from mets.training.evaluate import metrics
from mets.training.link_search import LinkScorer, rank_auc, single_changes

MALE, FEMALE = 0, 1


class CriteriaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_split("train")
        cls.small = cls.train.head(4000)
        codes = encode_patients(cls.small)
        codes[cfg.TARGET] = cls.small[cfg.TARGET]
        cls.codes = complete_rows(codes)
        cls.scorer = LinkScorer(cls.codes)
        rng = np.random.default_rng(0)
        cls.structure = tuple(() for _ in cfg.BINS)
        for _ in range(8):  # a few random links
            options = [m for m in single_changes(cls.structure) if None not in m]
            cls.structure = options[rng.integers(len(options))]
        cls.model = CriteriaModel.train(cls.small, cls.scorer.to_parents(cls.structure))

    def test_gender_label_is_corrected(self):
        hemoglobin = self.train.groupby(cfg.GENDER)["Hemoglobin(g/L)"].mean()
        self.assertGreater(hemoglobin[MALE], hemoglobin[FEMALE] + 10)
        self.assertNotIn(settings.RAW_GENDER, self.train)

    def assert_criterion(self, criterion, values, expected):
        self.assertEqual(evaluate_criteria(pd.DataFrame(values))[criterion].tolist(), expected)

    def test_boundaries(self):
        self.assert_criterion(WAIST_CRITERION, {cfg.WAIST: [89.9, 90, 84.9, 85, 90],
                                     cfg.GENDER: [MALE, MALE, FEMALE, FEMALE, np.nan]},
                   [0, 1, 0, 1, MISSING])
        self.assert_criterion(TG_CRITERION, {cfg.TRIGLYCERIDES: [1.69, 1.7, np.nan]}, [0, 1, MISSING])
        self.assert_criterion(HDL_CRITERION, {cfg.HDL: [1.03, 1.04, np.nan]}, [1, 0, MISSING])
        self.assert_criterion(BP_CRITERION, {cfg.SBP: [129, 130, 120, 120, np.nan, 120],
                                  cfg.DBP: [84, 70, 85, 70, 90, 70],
                                  cfg.HYPERTENSION: [0, 0, 0, 1, np.nan, np.nan]},
                   [0, 1, 1, 1, 1, MISSING])
        self.assert_criterion(GLUCOSE_CRITERION, {cfg.GLUCOSE: [6.09, 6.1, 5, np.nan, np.nan, 5],
                                       cfg.DIABETES: [0, 0, 1, 1, 0, np.nan]},
                   [0, 1, 1, 1, MISSING, 0])

    def test_cutoffs_can_be_learned_from_training_data(self):
        self.assertEqual(learn_cutoffs(self.train), (cfg.CUTOFFS, 0))

    def test_all_labs_known_gives_the_exact_rule(self):
        known = self.small[(evaluate_criteria(self.small) != MISSING).all(axis=1)]
        np.testing.assert_array_equal(self.model.predict_proba(known), has_mets(known))

    def test_fast_score_matches_the_full_network(self):
        parents = self.scorer.to_parents(self.structure)
        rows = self.small.loc[self.codes.index]
        fast = self.scorer.probabilities(self.structure)
        for fit, held_out in self.scorer.folds:
            model = CriteriaModel.train(rows.iloc[fit], parents)
            for scenario, p in fast.items():
                data = hide_labs(rows.iloc[held_out], settings.LAB_SCENARIOS[scenario])
                np.testing.assert_allclose(model.predict_proba(data), p[held_out], atol=1e-9)

    def test_rank_auc(self):
        rng = np.random.default_rng(1)
        y, p = rng.integers(0, 2, 500), rng.integers(0, 20, 500) / 20
        self.assertAlmostEqual(rank_auc(y, p), metrics(y, p)["roc_auc"])

    def test_predictions_match_pgmpy(self):
        sample = self.small.sample(10, random_state=0).astype(float)
        hidden = np.random.default_rng(2).random(sample.shape) < 0.4
        sample = sample.mask(hidden).drop(columns=cfg.TARGET)
        codes = encode_patients(sample, self.model.bins)
        np.testing.assert_allclose(self.model.predict_proba(sample),
                                   pgmpy_probabilities(self.model.network, codes), atol=1e-8)

    def test_any_missing_values_still_give_a_probability(self):
        rng = np.random.default_rng(3)
        data = self.small.drop(columns=cfg.TARGET).astype(float)
        p = self.model.predict_proba(data.mask(rng.random(data.shape) < 0.5))
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertTrue(0 < self.model.predict_proba(pd.DataFrame(index=[0]))[0] < 1)

    def test_saved_model_gives_the_same_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            self.model.save(path)
            data = hide_labs(self.small, [])
            np.testing.assert_array_equal(CriteriaModel.load(path).predict_proba(data),
                                          self.model.predict_proba(data))


if __name__ == "__main__":
    unittest.main()
