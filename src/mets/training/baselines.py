"""Ordinary Bayesian networks, kept to compare the main model against.

Here MetS is linked straight to the features, with no diagnostic criteria in between.
"""
import logging

from pgmpy.estimators import BicScore, HillClimbSearch, TreeSearch

from .. import config as cfg
from ..model import to_range_codes
from ..network import BayesianNetwork
from . import settings
from .data import complete_rows

logging.getLogger("pgmpy").setLevel(logging.ERROR)


# --- Ways to learn the links. Each takes complete training rows and returns {node: [parents]}. ---

def _as_parents(nodes, edges):
    return {n: [a for a, b in edges if b == n] for n in nodes}


def naive_bayes(codes, target):
    """MetS linked to every feature, no links between features. The simplest reference."""
    return {n: [] if n == target else [target] for n in codes.columns}


def tree_augmented(codes, target):
    """Naive Bayes plus the strongest single link between features."""
    root = next(c for c in codes.columns if c != target)
    model = TreeSearch(codes, root_node=root, n_jobs=1).estimate(
        estimator_type="tan", class_node=target, show_progress=False)
    return _as_parents(codes.columns, model.edges())


def hill_climb(codes, target):
    """Add, remove or reverse one link at a time while the BIC score improves."""
    model = HillClimbSearch(codes).estimate(
        scoring_method=BicScore(codes), max_indegree=settings.MAX_PARENTS, show_progress=False)
    return _as_parents(codes.columns, model.edges())


STRUCTURES = {"naive_bayes": naive_bayes, "tree_augmented": tree_augmented,
              "hill_climb": hill_climb}


class BaselineModel:
    """learn_structure is one of STRUCTURES."""

    def __init__(self, df, features, learn_structure):
        self.bins = {f: settings.BASELINE_BINS[f] for f in features}
        codes = to_range_codes(df, self.bins)
        codes[cfg.TARGET] = df[cfg.TARGET]
        cards = {f: len(cuts) + 1 for f, cuts in self.bins.items()} | {cfg.TARGET: 2}
        parents = learn_structure(complete_rows(codes), cfg.TARGET)
        self.network = BayesianNetwork(cfg.TARGET, cards, parents).fit(codes)

    def predict_proba(self, df):
        return self.network.predict_proba(to_range_codes(df, self.bins))
