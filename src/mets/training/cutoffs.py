"""Recover the diagnostic cutoffs from the data, as evidence that they are not just assumed."""
import numpy as np

from .. import config as cfg
from ..criteria import has_mets

SEARCH_RANGES = {
    "waist_men": np.arange(70, 111), "waist_women": np.arange(70, 111),
    "systolic": np.arange(110, 161), "diastolic": np.arange(70, 101),
    "glucose": np.round(np.arange(4.5, 7.5, 0.05), 2),
    "triglycerides": np.round(np.arange(1.0, 2.5, 0.02), 2),
    "hdl": np.round(np.arange(0.8, 1.6, 0.02), 2),
}


def learn_cutoffs(df):
    """Recover the cutoffs from labelled data alone, starting from each measurement's median.

    Adjusts one cutoff at a time until the number of wrong labels stops falling.
    Returns (cutoffs, wrong labels).
    """
    men, women = df[df[cfg.GENDER] == 0], df[df[cfg.GENDER] == 1]
    start = {"waist_men": men[cfg.WAIST], "waist_women": women[cfg.WAIST],
             "systolic": df[cfg.SBP], "diastolic": df[cfg.DBP], "glucose": df[cfg.GLUCOSE],
             "triglycerides": df[cfg.TRIGLYCERIDES], "hdl": df[cfg.HDL]}
    cutoffs = {k: float(v.median()) for k, v in start.items()}
    y = df[cfg.TARGET].to_numpy()

    def errors(c):
        return int((has_mets(df, c).to_numpy() != y).sum())

    best = errors(cutoffs)
    while True:
        before = best
        for name, values in SEARCH_RANGES.items():
            wrong = [errors({**cutoffs, name: v}) for v in values]
            if min(wrong) < best:
                best = min(wrong)
                cutoffs[name] = float(values[int(np.argmin(wrong))])
        if best == before:
            return cutoffs, best
