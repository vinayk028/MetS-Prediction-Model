"""The main model: raw patient values in, MetS probability out."""
import json

import numpy as np
import pandas as pd

from . import config as cfg
from .criteria import (BP_CRITERION, CRITERIA, GLUCOSE_CRITERION, HDL_CRITERION, LAB_CRITERIA,
                       TG_CRITERION, WAIST_CRITERION, evaluate_criteria)
from .network import MISSING, BayesianNetwork


def to_range_codes(df, bins):
    """Turn raw values into range codes. Missing values or absent columns become MISSING."""
    codes = {}
    for col, cuts in bins.items():
        values = (df[col] if col in df else pd.Series(np.nan, df.index)).to_numpy(dtype=float)
        codes[col] = np.where(np.isnan(values), MISSING, np.digitize(values, cuts))
    return pd.DataFrame(codes, index=df.index)


def encode_patients(df, bins=cfg.BINS, cutoffs=cfg.CUTOFFS):
    """Range codes for the features plus met / not met / missing for each criterion."""
    return pd.concat([to_range_codes(df, bins), evaluate_criteria(df, cutoffs)], axis=1)


class CriteriaModel:
    """The main model: measurements -> five criteria -> MetS.

    Known measurements settle their criterion exactly, as a doctor would. A missing lab is
    estimated from the other values, using tables learned from the training data.

    calibration: {which labs are known: [slope, intercept]}, see training/calibration.py.
    cutoff: probability from which a patient is "higher risk".
    """

    LAB_PARENTS = {GLUCOSE_CRITERION: [], TG_CRITERION: [GLUCOSE_CRITERION],
                   HDL_CRITERION: [GLUCOSE_CRITERION, TG_CRITERION]}

    def __init__(self, bins, cutoffs, network, calibration=None, cutoff=0.5):
        self.bins, self.cutoffs, self.network = bins, cutoffs, network
        self.calibration, self.cutoff = calibration or {}, cutoff

    @classmethod
    def train(cls, df, feature_parents):
        """feature_parents: {feature: [parents]} from a structure search."""
        bins = {f: cfg.BINS[f] for f in feature_parents}
        cards = {f: len(cuts) + 1 for f, cuts in bins.items()}
        cards |= dict.fromkeys([*CRITERIA, cfg.TARGET], 2)
        network = BayesianNetwork(cfg.TARGET, cards, {**cls.LAB_PARENTS, **feature_parents})
        network.fit(encode_patients(df, bins))
        for node, (parents, table) in cls._rules(bins, cfg.CUTOFFS).items():
            network.parents[node], network.tables[node] = parents, table
        return cls(bins, dict(cfg.CUTOFFS), network)

    @staticmethod
    def _rules(bins, cutoffs):
        """Fixed tables: the waist and blood pressure criteria, and 'at least 3 of 5'."""
        def at_least(feature, cutoff):  # the cutoff must be a range edge for this to be exact
            return np.arange(len(bins[feature]) + 1) > bins[feature].index(cutoff)

        def table(met):
            return np.stack([~met, met], axis=-1).astype(float)

        waist = np.stack([at_least(cfg.WAIST, cutoffs["waist_men"]),
                          at_least(cfg.WAIST, cutoffs["waist_women"])], axis=-1)
        bp = (at_least(cfg.SBP, cutoffs["systolic"])[:, None, None]
              | at_least(cfg.DBP, cutoffs["diastolic"])[:, None]
              | np.array([False, True]))
        return {
            WAIST_CRITERION: ([cfg.WAIST, cfg.GENDER], table(waist)),
            BP_CRITERION: ([cfg.SBP, cfg.DBP, cfg.HYPERTENSION], table(bp)),
            cfg.TARGET: (list(CRITERIA),
                         table(np.indices([2] * 5).sum(axis=0) >= cfg.CRITERIA_NEEDED)),
        }

    def predict_proba(self, df):
        """P(MetS). Exactly 0 or 1 when the known values already settle the diagnosis."""
        codes = encode_patients(df, self.bins, self.cutoffs)
        p = self.network.predict_proba(codes)
        patterns = lab_patterns(codes)
        for pattern, (slope, intercept) in self.calibration.items():
            rows = (patterns == pattern) & (p > 0) & (p < 1)
            p[rows] = 1 / (1 + np.exp(-(slope * log_odds(p[rows]) + intercept)))
        return p

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"bins": self.bins, "cutoffs": self.cutoffs,
                       "calibration": self.calibration, "cutoff": self.cutoff,
                       "network": self.network.to_dict()}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["bins"], d["cutoffs"], BayesianNetwork.from_dict(d["network"]),
                   d["calibration"], d["cutoff"])


def log_odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def lab_patterns(codes):
    """Which lab criteria are known per row (glucose, triglycerides, HDL), e.g. '100'."""
    known = (codes[LAB_CRITERIA] != MISSING).to_numpy().astype(int)
    return np.array(["".join(map(str, row)) for row in known])
