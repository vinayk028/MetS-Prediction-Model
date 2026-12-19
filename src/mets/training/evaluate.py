"""Metrics, and the reports built from them."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .. import config as cfg
from . import settings
from .data import hide_labs


def metrics(y, p, cutoff=0.5):
    pred = np.asarray(p) >= cutoff
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, p),
        "avg_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
    }


def cutoff_for_recall(y, p, recall):
    """Highest cutoff that still finds at least `recall` of the true cases."""
    cases = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    return float(cases[int(np.ceil(recall * len(cases))) - 1])


def calibration_error(y, p, n_groups=10):
    """Average gap between predicted and actual rates, over equal-sized groups of patients."""
    order = np.argsort(p, kind="stable")
    groups = np.array_split(order, n_groups)
    y, p = np.asarray(y), np.asarray(p)
    return sum(len(g) * abs(p[g].mean() - y[g].mean()) for g in groups) / len(p)


def auc_difference(y, p_new, p_old, n_samples=1000):
    """ROC AUC gain of p_new over p_old on the same patients: (gain, low, high), 95% interval."""
    y, p_new, p_old = map(np.asarray, (y, p_new, p_old))
    rng, gains = np.random.default_rng(settings.SEED), []
    for _ in range(n_samples):
        i = rng.integers(0, len(y), len(y))
        gains.append(roc_auc_score(y[i], p_new[i]) - roc_auc_score(y[i], p_old[i]))
    low, high = np.percentile(gains, [2.5, 97.5])
    return roc_auc_score(y, p_new) - roc_auc_score(y, p_old), low, high


def scenario_report(models, data):
    """Metrics per set of known labs. models: {name: (model, cutoff)}."""
    y, rows = data[cfg.TARGET], []
    for scenario, known in settings.LAB_SCENARIOS.items():
        for extra_tests in (True, False):
            visible = hide_labs(data, known)
            if not extra_tests:
                visible = visible.drop(columns=cfg.EXTRA_TESTS)
            for name, (model, cutoff) in models.items():
                p = model.predict_proba(visible)
                rows.append({"labs": scenario, "uric acid + GGT": extra_tests, "model": name,
                             **metrics(y, p, cutoff),
                             "flagged": (p >= cutoff).mean(), "settled": ((p == 0) | (p == 1)).mean(),
                             "calibration_error": calibration_error(y, p)})
    return pd.DataFrame(rows).round(4)
