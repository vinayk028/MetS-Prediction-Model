"""Column names and model settings, shared by prediction and training."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "final.json"

# --- Columns ---
TARGET = "Metabolic syndrome(0=no, 1=yes)"
# The raw header says 0=female, 1=male, but that is swapped: in the training data group 1 has
# lower hemoglobin (129 vs 152 g/L), creatinine (61 vs 80) and waist (75 vs 87 cm), and 0.2%
# of it smokes vs 12%. The column is renamed on load; its 0/1 values are unchanged.
GENDER = "Gender(0=male, 1=female)"
WAIST = "Waist circumference(cm)"
SBP = "Systolic blood pressure(mmHg)"
DBP = "Diastolic blood pressure(mmHg)"
AGE = "Age(years)"
FATTY_LIVER = "Previous fatty liver (0=no, 1=yes)"
HYPERTENSION = "Previous hypertension(0=no, 1=yes)"
DIABETES = "Previous diabetes(0=no, 1=yes)"
GLUCOSE = "Fasting blood glucose(mmol/L)"
TRIGLYCERIDES = "Triglycerides(mmol/L)"
HDL = "High-density lipoprotein cholesterol(mmol/L)"
URIC_ACID = "Uric acid(umol/L)"
GGT = "Glutamyl transpeptidase(U/L)"

DIAGNOSTIC_LABS = [GLUCOSE, TRIGLYCERIDES, HDL]  # settle a criterion; may be blank
EXTRA_TESTS = [URIC_ACID, GGT]                   # help the estimate; may be blank

# --- Ranges ---
# Cut points for each basic feature: a value equal to a cut point belongs to the higher range.
# Waist, blood pressure and uric acid follow clinical thresholds; the rest are even-sized steps.
BINS = {
    WAIST: [70, 75, 80, 85, 90, 95, 100],
    SBP: [110, 120, 130, 140, 160],
    DBP: [70, 80, 85, 90, 100],
    AGE: [30, 40, 50, 60, 70],
    GENDER: [1],
    FATTY_LIVER: [1],
    HYPERTENSION: [1],
    DIABETES: [1],
    URIC_ACID: [240, 300, 360, 420, 480],
    GGT: [15, 25, 40, 60],
}
SMOOTHING = 10.0  # equivalent sample size of the uniform (BDeu) prior

# --- Diagnosis ---
# MetS = at least CRITERIA_NEEDED of five criteria. training/cutoffs.py recovers these cutoffs
# from the training data.
CUTOFFS = {
    "waist_men": 90, "waist_women": 85,  # cm, at or above
    "systolic": 130, "diastolic": 85,    # mmHg, at or above; past hypertension also counts
    "glucose": 6.1,                      # mmol/L, at or above; past diabetes also counts
    "triglycerides": 1.7,                # mmol/L, at or above
    "hdl": 1.04,                         # mmol/L, below
}
CRITERIA_NEEDED = 3
