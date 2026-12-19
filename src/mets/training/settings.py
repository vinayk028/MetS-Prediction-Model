"""Paths and settings used only for training."""
from ..config import BINS, DIAGNOSTIC_LABS, EXTRA_TESTS, GLUCOSE, HDL, ROOT, TRIGLYCERIDES

DATA_PATH = ROOT / "data" / "MetS_Dataset.csv"
FEATURES_DIR = ROOT / "outputs" / "features"
BASELINES_DIR = ROOT / "outputs" / "baselines"
MODEL_DIR = ROOT / "outputs" / "model"

SEED = 42
CV_FOLDS = 5
GA_SEEDS = (0, 1, 2)  # independent runs of both genetic algorithms, to see how stable they are
TARGET_RECALL = 0.90  # share of MetS cases screening should find

# --- Columns that only training handles ---
RAW_GENDER = "Gender(0=female, 1=male)"  # swapped in the dataset; see GENDER in config.py
SMOKING = "Smoking(0=never smoked,1=smoking,2=quit)"
DRINKING = "Drinking(0=never,1=occasional drinking,2=regular drinking,3=quit drinking)"

# Screening must not see the diagnostic blood tests. Total and LDL cholesterol are excluded
# too: they come from the same lipid panel, and TC - LDL - HDL tracks triglycerides.
GLUCOSE_AND_LIPID_TESTS = [*DIAGNOSTIC_LABS, "Total cholesterol(mmol/L)",
                          "Low density lipoprotein cholesterol(mmol/L)"]
# Which lab results a patient may have. Every other lab column is hidden in that scenario.
LAB_SCENARIOS = {"no labs": [], "glucose only": [GLUCOSE],
                 "triglycerides + HDL": [TRIGLYCERIDES, HDL], "all labs": DIAGNOSTIC_LABS}

# --- Feature selection ---
# mode -> columns the model may not use. "screening" is the one the networks build on.
MODES = {"screening": GLUCOSE_AND_LIPID_TESTS, "full": []}

MAX_MISSING = 0.30        # drop columns missing more often than this in training
MIN_TARGET_CORR = 0.08    # threshold from the original notebook
MAX_PAIR_CORR = 0.90      # of two near-duplicates, keep the one closer to the target
FEATURE_GA_POPULATION = 24
FEATURE_GA_GENERATIONS = 30
FEATURE_GA_PATIENCE = 8   # stop after this many generations without improvement
FEATURE_PENALTY = 0.0005  # fitness cost per feature, so ties go to the smaller subset

# --- Link search ---
MAX_PARENTS = 3     # keeps probability tables small
LINK_COST = 0.0001  # a link must add at least this much ROC AUC to be worth keeping
LINK_GA_POPULATION = 60
LINK_GA_GENERATIONS = 150
LINK_GA_PATIENCE = 30

# --- Baseline networks ---
# The baselines use every feature that selection agreed on, including three blood counts.
BLOOD_COUNT_BINS = {
    "Hemoglobin(g/L)": [120, 130, 140, 150, 160],
    "White blood cell count(10^9/L)": [5, 6, 7, 8, 10],
    "Lymphocyte count(10^9/L)": [1.5, 2.0, 2.5, 3.0],
}
BASELINE_BINS = {**BINS, **BLOOD_COUNT_BINS}
BASELINE_OPTIONAL_INPUTS = [*EXTRA_TESTS, *BLOOD_COUNT_BINS]
