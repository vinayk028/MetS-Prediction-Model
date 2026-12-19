"""Load, clean and split the dataset."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import DBP, GENDER, SBP, TARGET, WAIST
from ..network import MISSING
from .settings import DATA_PATH, DRINKING, GLUCOSE_AND_LIPID_TESTS, RAW_GENDER, SEED, SMOKING

CATEGORY_CODES = [
    (SMOKING, "Smoking", {1: "current", 2: "quit"}),
    (DRINKING, "Drinking", {1: "occasional", 2: "regular", 3: "quit"}),
]


def clean(df):
    """Blank impossible readings and turn nominal codes into yes/no columns.

    Missing values are kept as NaN; no patient is dropped for an incomplete record.
    """
    df = df.rename(columns={RAW_GENDER: GENDER})  # see config: the raw label is swapped
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)

    df.loc[df[WAIST] < 40, WAIST] = np.nan
    bad_bp = (df[SBP] < 60) | (df[DBP] >= df[SBP])
    df.loc[bad_bp, [SBP, DBP]] = np.nan

    # The codes are categories, not amounts (2 = "quit" is not twice 1 = "smoking").
    for col, name, codes in CATEGORY_CODES:
        for code, label in codes.items():
            df[f"{name}: {label}"] = (df[col] == code).astype(float).where(df[col].notna())
        df = df.drop(columns=col)
    return df


def load_data(path=DATA_PATH):
    return clean(pd.read_csv(path, skiprows=1, low_memory=False))


def make_splits(y):
    """Stratified 60/20/20 split. Returns a Series of 'train' / 'val' / 'test'."""
    train, rest = train_test_split(y.index, test_size=0.4, stratify=y, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=y.loc[rest], random_state=SEED)
    split = pd.Series("train", index=y.index, name="split")
    split[val], split[test] = "val", "test"
    return split


def load_split(name):
    """The patients in one split: 'train', 'val' or 'test'."""
    df = load_data()
    return df[make_splits(df[TARGET]) == name]


def hide_labs(df, known):
    """The same patients with only the `known` diagnostic lab results."""
    return df.drop(columns=[c for c in GLUCOSE_AND_LIPID_TESTS if c not in known])


def complete_rows(codes):
    """Only the patients with no missing value."""
    return codes[(codes != MISSING).all(axis=1)]
