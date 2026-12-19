"""Run with:  python -m unittest discover tests"""
import unittest

import numpy as np

import helpers  # noqa: F401  puts src/ on the path
from mets import config as cfg
from mets.model import encode_patients
from mets.training import settings
from mets.training.baselines import hill_climb, naive_bayes, tree_augmented
from mets.training.data import complete_rows, load_data
from mets.training.evaluate import auc_difference
from mets.training.link_search import (MAX_FEATURE_PARENTS, LinkScorer, _stuck_in_loop,
                                       genetic_search, greedy_search, repair_links, single_changes)


def random_structure(n, rng):
    """Random parents that may contain loops and links to left-out features."""
    return [None if rng.random() < 0.2 else
            tuple(sorted(rng.choice([p for p in range(n) if p != f],
                                    rng.integers(0, MAX_FEATURE_PARENTS + 1), replace=False).tolist()))
            for f in range(n)]


class LinkSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = settings.LINK_GA_GENERATIONS, settings.LINK_GA_POPULATION
        settings.LINK_GA_GENERATIONS, settings.LINK_GA_POPULATION = 8, 16
        df = load_data().head(5000)
        codes = encode_patients(df)
        codes[cfg.TARGET] = df[cfg.TARGET]
        complete = complete_rows(codes)
        cls.scorer = LinkScorer(complete)
        rng = np.random.default_rng(0)
        cls.starts = [cls.scorer.from_parents(learn(complete[[*cfg.BINS, cfg.TARGET]], cfg.TARGET), rng)
                      for learn in (naive_bayes, tree_augmented, hill_climb)]

    @classmethod
    def tearDownClass(cls):
        settings.LINK_GA_GENERATIONS, settings.LINK_GA_POPULATION = cls.old

    def assertValid(self, s):
        self.assertFalse(_stuck_in_loop(s))
        for ps in s:
            if ps is not None:
                self.assertLessEqual(len(ps), MAX_FEATURE_PARENTS)
                self.assertTrue(all(s[p] is not None for p in ps))

    def test_repair_and_moves_give_valid_structures(self):
        rng = np.random.default_rng(2)
        for _ in range(50):
            s = repair_links(random_structure(8, rng), rng)
            self.assertValid(s)
            for m in single_changes(s):
                self.assertValid(m)
                self.assertNotEqual(m, s)

    def test_searches_never_lose_to_their_starts_and_are_repeatable(self):
        best_start = max(map(self.scorer.fitness, self.starts))
        greedy = greedy_search(self.scorer, self.starts[:1])
        self.assertGreaterEqual(self.scorer.fitness(greedy), self.scorer.fitness(self.starts[0]))
        first = genetic_search(self.scorer, self.starts, seed=3)
        self.assertValid(first)
        self.assertGreaterEqual(self.scorer.fitness(first), best_start)
        self.assertEqual(first, genetic_search(self.scorer, self.starts, seed=3))

    def test_searches_find_a_known_answer(self):
        answer = ((), (0,), (0, 1), (2,))

        class ToyScorer:
            def fitness(self, s):
                # Links missing or extra; a left-out feature counts as three wrong links.
                return -sum(3 if ps is None else len(set(ps) ^ set(wanted))
                            for ps, wanted in zip(s, answer))

        start = ((), (), (), ())
        self.assertEqual(greedy_search(ToyScorer(), [start]), answer)
        self.assertEqual(genetic_search(ToyScorer(), [start], seed=0), answer)

    def test_auc_difference(self):
        rng = np.random.default_rng(5)
        y = rng.integers(0, 2, 2000)
        good, poor = y + rng.normal(size=2000), y + rng.normal(scale=4, size=2000)
        self.assertGreater(auc_difference(y, good, poor, 200)[1], 0)
        self.assertEqual(auc_difference(y, good, good, 50), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
