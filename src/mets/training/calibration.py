"""Make the percentages match real rates, learned from training patients only."""
from itertools import combinations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .. import config as cfg
from ..criteria import evaluate_criteria
from ..model import CriteriaModel, lab_patterns, log_odds
from . import settings

def learn_calibration(df, feature_parents):
    """Correct over- or under-confident probabilities, separately for each set of known labs.

    Uses training patients only, each scored by a network that was not fitted on them.
    Half the copies also lack the two optional blood tests, as many real patients will.
    """
    labs, optional = cfg.DIAGNOSTIC_LABS, cfg.EXTRA_TESTS
    subsets = [list(s) for n in range(3) for s in combinations(labs, n)]  # at least one missing
    folds = StratifiedKFold(settings.CV_FOLDS, shuffle=True, random_state=settings.SEED)
    scored = []
    for fit, held_out in folds.split(df, df[cfg.TARGET]):
        model = CriteriaModel.train(df.iloc[fit], feature_parents)
        for known in subsets:
            for extra in (optional, []):
                hidden = [c for c in labs + optional if c not in known + extra]
                data = df.iloc[held_out].drop(columns=hidden)
                scored.append(pd.DataFrame({
                    "p": model.predict_proba(data), "y": data[cfg.TARGET],
                    "pattern": lab_patterns(evaluate_criteria(data, model.cutoffs))}))
    scored = pd.concat(scored).query("0 < p < 1")
    calibration = {}
    for pattern, rows in scored.groupby("pattern"):
        fitted = LogisticRegression(C=1e6).fit(log_odds(rows[["p"]].to_numpy()), rows["y"])
        calibration[pattern] = [float(fitted.coef_[0, 0]), float(fitted.intercept_[0])]
    return calibration
