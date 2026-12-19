"""Check one patient's values and turn the model's answer into a safe, readable result."""
from dataclasses import dataclass
from datetime import date

import pandas as pd

from . import config as cfg
from .criteria import CRITERIA, GLUCOSE_CRITERION, HDL_CRITERION, TG_CRITERION, evaluate_criteria
from .network import MISSING

OLD_TEST_DAYS = 180  # warn when lab results are older than this
# Divide a mg/dL result by this to get mmol/L. Chosen so the usual mg/dL limits (110, 150, 40)
# land exactly on the model's limits (6.1, 1.7, 1.04).
MG_DL_PER_MMOL_L = {"glucose": 18.0, "triglycerides": 88.2, "hdl": 38.46}


@dataclass(frozen=True)
class Field:
    key: str
    column: str
    label: str
    low: float = 0
    high: float = 1
    required: bool = True
    hint: str = ""          # shown when a value looks like another unit
    hint_range: tuple = ()  # values that suggest that other unit

    @property
    def yes_no(self):
        return (self.low, self.high) == (0, 1)


def _mg_dl_hint(key):
    return f"mg/dL: divide by {MG_DL_PER_MMOL_L[key]:g}"


FIELDS = [
    Field("age", cfg.AGE, "Age (years)", 18, 110),
    Field("waist", cfg.WAIST, "Waist (cm)", 50, 200,
          hint="inches: multiply by 2.54", hint_range=(20, 50)),
    Field("systolic", cfg.SBP, "Systolic blood pressure (mmHg)", 60, 260),
    Field("diastolic", cfg.DBP, "Diastolic blood pressure (mmHg)", 30, 160),
    Field("hypertension", cfg.HYPERTENSION, "Ever diagnosed with high blood pressure"),
    Field("diabetes", cfg.DIABETES, "Ever diagnosed with diabetes"),
    Field("fatty_liver", cfg.FATTY_LIVER, "Ever diagnosed with fatty liver"),
    Field("glucose", cfg.GLUCOSE, "Fasting glucose (mmol/L)", 2, 35, False,
          _mg_dl_hint("glucose"), (35, 700)),
    Field("triglycerides", cfg.TRIGLYCERIDES, "Triglycerides (mmol/L)", 0.1, 30, False,
          _mg_dl_hint("triglycerides"), (30, 3000)),
    Field("hdl", cfg.HDL, "HDL cholesterol (mmol/L)", 0.1, 5, False,
          _mg_dl_hint("hdl"), (5, 200)),
    Field("uric_acid", cfg.URIC_ACID, "Uric acid (umol/L)", 50, 1500, False,
          "mg/dL: multiply by 59.5", (1, 25)),
    Field("ggt", cfg.GGT, "GGT (U/L)", 1, 3000, False),
]
LAB_FIELDS = [f for f in FIELDS if not f.required]
KEYS = {"gender", "values_confirmed", "lab_date", *(f.key for f in FIELDS)}
TEST_FOR = {GLUCOSE_CRITERION: "fasting glucose", TG_CRITERION: "triglycerides",
            HDL_CRITERION: "HDL cholesterol"}
CRITERION_STATES = {1: "met", 0: "not met", MISSING: "unknown"}
UNCERTAIN = ("higher_risk", "lower_risk")  # statuses where the probability matters


class InvalidPatient(ValueError):
    """Raised with every problem found, so they can all be fixed at once."""

    def __init__(self, problems):
        super().__init__("\n".join(problems))
        self.problems = problems


def check_patient(patient, today=None):
    """Validate raw input. Returns (one-row DataFrame, warnings) or raises InvalidPatient."""
    problems = [f"Unknown field '{key}'." for key in sorted(set(patient) - KEYS)]
    if patient.get("values_confirmed") is not True:
        problems.append("Please confirm that every value is a real measurement or lab result, "
                        "not a guess. Leave a lab test blank if you have not had it.")
    row, value_problems = _read_values(patient)
    date_problem, warnings = _check_lab_date(patient, today or date.today())
    problems += value_problems + date_problem
    if problems:
        raise InvalidPatient(problems)
    return pd.DataFrame([row]), warnings


def _is_blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


def _read_values(patient):
    """Returns ({column: number}, problems)."""
    row, problems = {}, []
    gender = str(patient.get("gender") or "").strip().lower()
    if gender in ("male", "female"):
        row[cfg.GENDER] = float(gender == "female")
    else:
        problems.append("Gender must be 'male' or 'female'.")
    for field in FIELDS:
        raw = patient.get(field.key)
        if _is_blank(raw):
            if field.required:
                problems.append(f"{field.label} is required.")
            continue
        try:
            row[field.column] = value = _to_number(raw)
        except (TypeError, ValueError):
            problems.append(f"{field.label}: '{raw}' is not a valid value.")
            continue
        problem = _range_problem(field, value)
        if problem:
            problems.append(problem)
    if row.get(cfg.DBP, 0) >= row.get(cfg.SBP, float("inf")):
        problems.append("Diastolic blood pressure must be lower than systolic.")
    return row, problems


def _to_number(raw):
    """Accepts numbers, numbers as text, true/false and yes/no."""
    if isinstance(raw, str) and raw.strip().lower() in ("yes", "no"):
        return float(raw.strip().lower() == "yes")
    return float(raw)


def _range_problem(field, value):
    """What is wrong with the value, or None."""
    if field.yes_no:
        return None if value in (0, 1) else f"{field.label}: answer yes or no."
    if field.low <= value <= field.high:  # False for "nan"
        return None
    problem = (f"{field.label}: {value:g} is outside the possible range "
               f"{field.low:g} to {field.high:g}.")
    if field.hint and field.hint_range[0] <= value <= field.hint_range[1]:
        problem += f" Is it in another unit? If {field.hint}."
    return problem


def _check_lab_date(patient, today):
    """Returns (problems, warnings). The date only matters if a lab result is given."""
    if all(_is_blank(patient.get(field.key)) for field in LAB_FIELDS):
        return [], []
    try:
        taken = date.fromisoformat(str(patient.get("lab_date") or "").strip())
    except ValueError:
        return ["Enter the lab test date as YYYY-MM-DD."], []
    age = (today - taken).days
    if age < 0:
        return ["The lab test date is in the future."], []
    if age > OLD_TEST_DAYS:
        return [], [f"The lab results are {age} days old. A newer test would be more reliable."]
    return [], []


def assess_patient(model, patient, today=None):
    """Full result for one patient. Only says yes or no when the known values prove it."""
    data, warnings = check_patient(patient, today)
    criteria = evaluate_criteria(data, model.cutoffs).iloc[0]
    probability = float(model.predict_proba(data)[0])
    missing_tests = [TEST_FOR[c] for c in CRITERIA if criteria[c] == MISSING]
    status, message = _conclusion(int((criteria == 1).sum()), missing_tests,
                                  probability >= model.cutoff)
    return {
        "status": status,
        "message": message,
        "probability": round(probability, 3),
        "criteria": {c.removeprefix("Criterion: "): CRITERION_STATES[criteria[c]] for c in CRITERIA},
        "missing_tests": missing_tests,
        "main_factors": _main_factors(model, data, probability) if status in UNCERTAIN else [],
        "warnings": warnings,
        "note": "This is a screening aid and does not replace a doctor's diagnosis.",
    }


def _conclusion(n_met, missing_tests, is_higher_risk):
    """Returns (status, message). Each unknown criterion has exactly one missing test."""
    tests = ", ".join(missing_tests)
    if n_met >= cfg.CRITERIA_NEEDED:
        return "meets_criteria", (f"Meets the criteria for metabolic syndrome ({n_met} met, "
                                  f"{cfg.CRITERIA_NEEDED} needed). Please see a doctor.")
    if n_met + len(missing_tests) < cfg.CRITERIA_NEEDED:
        return "does_not_meet_criteria", (
            "Does not meet the criteria for metabolic syndrome with these values.")
    if is_higher_risk:
        return "higher_risk", f"Higher risk. Get these tests to confirm: {tests}."
    return "lower_risk", (
        f"Lower risk, but not ruled out. These tests are needed to be sure: {tests}.")


def _main_factors(model, data, probability, top=3):
    """The values that move this patient's risk most, by leaving each one out in turn."""
    labels = {f.column: f.label for f in FIELDS} | {cfg.GENDER: "Gender"}
    without = pd.concat([data.assign(**{c: float("nan")}) for c in data.columns])
    changes = sorted(zip(data.columns, probability - model.predict_proba(without)),
                     key=lambda c: -abs(c[1]))[:top]
    return [{"factor": labels[c], "effect": "raises risk" if d > 0 else "lowers risk",
             "change": round(float(d), 3)} for c, d in changes if abs(d) >= 0.005]
