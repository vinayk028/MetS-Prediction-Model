"""The five diagnostic criteria. In this dataset MetS = at least three of them."""
import numpy as np
import pandas as pd

from . import config as cfg
from .network import MISSING

WAIST_CRITERION = "Criterion: high waist"
BP_CRITERION = "Criterion: high blood pressure"
GLUCOSE_CRITERION = "Criterion: high glucose"
TG_CRITERION = "Criterion: high triglycerides"
HDL_CRITERION = "Criterion: low HDL"
LAB_CRITERIA = [GLUCOSE_CRITERION, TG_CRITERION, HDL_CRITERION]
CRITERIA = [WAIST_CRITERION, BP_CRITERION, *LAB_CRITERIA]


def evaluate_criteria(df, cutoffs=cfg.CUTOFFS):
    """1 = met, 0 = not met, MISSING = cannot tell from the values given."""
    def column(name):
        return (df[name] if name in df else pd.Series(np.nan, df.index)).to_numpy(dtype=float)

    def test(values, met):
        return np.where(np.isnan(values), np.nan, met)

    def any_of(*tests):  # one met is enough; "not met" needs every part to be known
        tests = np.stack(tests)
        return np.where((tests == 1).any(axis=0), 1,
                        np.where(np.isnan(tests).any(axis=0), np.nan, 0))

    waist, gender = column(cfg.WAIST), column(cfg.GENDER)
    sbp, dbp, glucose = column(cfg.SBP), column(cfg.DBP), column(cfg.GLUCOSE)
    tg, hdl = column(cfg.TRIGLYCERIDES), column(cfg.HDL)
    waist_cutoff = np.where(gender == 1, cutoffs["waist_women"], cutoffs["waist_men"])
    result = {
        WAIST_CRITERION: test(waist + gender, waist >= waist_cutoff),  # needs both values
        BP_CRITERION: any_of(test(sbp, sbp >= cutoffs["systolic"]),
                             test(dbp, dbp >= cutoffs["diastolic"]), column(cfg.HYPERTENSION)),
        GLUCOSE_CRITERION: any_of(test(glucose, glucose >= cutoffs["glucose"]),
                                  column(cfg.DIABETES)),
        TG_CRITERION: test(tg, tg >= cutoffs["triglycerides"]),
        HDL_CRITERION: test(hdl, hdl < cutoffs["hdl"]),
    }
    # If only the diabetes history is blank, trust the glucose result: assuming "no diabetes"
    # loses far less than ignoring a real measurement.
    settled = np.isnan(result[GLUCOSE_CRITERION]) & ~np.isnan(glucose)
    result[GLUCOSE_CRITERION][settled] = 0
    return pd.DataFrame(result, index=df.index).fillna(MISSING).astype(int)


def has_mets(df, cutoffs=cfg.CUTOFFS):
    """The diagnosis itself, for patients with every criterion known."""
    return ((evaluate_criteria(df, cutoffs) == 1).sum(axis=1) >= cfg.CRITERIA_NEEDED).astype(int)
