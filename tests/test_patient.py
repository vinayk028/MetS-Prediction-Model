"""Run with:  python -m unittest discover tests"""
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np

import helpers  # noqa: F401  puts src/ on the path
from mets import config as cfg
from mets.criteria import LAB_CRITERIA
from mets.model import CriteriaModel
from mets.patient import InvalidPatient, assess_patient, check_patient
from mets.training.calibration import learn_calibration
from mets.training.data import hide_labs, load_data
from mets.training.evaluate import calibration_error

TODAY = date(2026, 12, 17)
BASE = {"gender": "male", "age": 50, "waist": 85, "systolic": 120, "diastolic": 75,
        "hypertension": "no", "diabetes": "no", "fatty_liver": "no", "values_confirmed": True}
LABS = {"glucose": 5.0, "triglycerides": 1.0, "hdl": 1.4, "lab_date": "2026-12-01"}


class PatientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data().head(8000)
        cls.parents = {f: list(LAB_CRITERIA) for f in cfg.BINS}
        cls.model = CriteriaModel.train(cls.df, cls.parents)
        cls.raw = hide_labs(cls.df, [])
        cls.raw_p = cls.model.predict_proba(cls.raw)
        cls.model.calibration = learn_calibration(cls.df, cls.parents)
        cls.model.cutoff = 0.2

    def problems(self, **changes):
        with self.assertRaises(InvalidPatient) as caught:
            check_patient({**BASE, **changes}, TODAY)
        return " ".join(caught.exception.problems)

    def result(self, **changes):
        return assess_patient(self.model, {**BASE, **changes}, TODAY)

    def test_guesses_must_be_ruled_out(self):
        for answer in (False, None, "yes"):
            self.assertIn("not a guess", self.problems(values_confirmed=answer))

    def test_invalid_values_are_rejected(self):
        self.assertIn("required", self.problems(waist=None))
        self.assertIn("required", self.problems(hypertension=""))
        self.assertIn("not a valid value", self.problems(age="fifty"))
        self.assertIn("outside", self.problems(systolic=20))
        self.assertIn("outside", self.problems(age=float("nan")))
        self.assertIn("lower than systolic", self.problems(diastolic=130))
        self.assertIn("yes or no", self.problems(diabetes=2))
        self.assertIn("male", self.problems(gender="1"))
        self.assertIn("Unknown field 'sugar'", self.problems(sugar=5))

    def test_wrong_units_are_explained(self):
        lab = {"lab_date": "2026-12-01"}
        self.assertIn("mg/dL", self.problems(glucose=110, **lab))
        self.assertIn("mg/dL", self.problems(triglycerides=150, **lab))
        self.assertIn("mg/dL", self.problems(hdl=45, **lab))
        self.assertIn("mg/dL", self.problems(uric_acid=6, **lab))
        self.assertIn("inches", self.problems(waist=36))

    def test_lab_dates(self):
        self.assertIn("date", self.problems(glucose=5))
        self.assertIn("future", self.problems(glucose=5, lab_date="2027-01-01"))
        self.assertEqual(check_patient({**BASE, **LABS}, TODAY)[1], [])
        self.assertIn("days old", check_patient({**BASE, **LABS, "lab_date": "2025-01-01"}, TODAY)[1][0])

    def test_gender_uses_the_right_waist_cutoff(self):
        # 87 cm is high for a woman but not for a man.
        self.assertEqual(self.result(waist=87)["criteria"]["high waist"], "not met")
        self.assertEqual(self.result(waist=87, gender="female")["criteria"]["high waist"], "met")

    def test_firm_answers_only_when_proven(self):
        self.assertEqual(self.result(**LABS)["status"], "does_not_meet_criteria")
        # Three criteria are met without any lab result.
        proven = self.result(waist=100, systolic=150, diabetes="yes")
        self.assertEqual((proven["status"], proven["probability"]), ("meets_criteria", 1))
        # None met, but three labs unknown: cannot be ruled out.
        open_case = self.result()
        self.assertEqual(open_case["status"], "lower_risk")
        self.assertIn("not ruled out", open_case["message"])
        self.assertEqual(len(open_case["missing_tests"]), 3)
        risky = self.result(waist=110, systolic=160, fatty_liver="yes")
        self.assertEqual(risky["status"], "higher_risk")
        self.assertTrue(risky["main_factors"])

    def test_settled_status_always_agrees_with_the_probability(self):
        rng = np.random.default_rng(0)
        for _ in range(150):
            patient = {**BASE, "gender": rng.choice(["male", "female"]),
                       "waist": rng.integers(60, 120), "systolic": rng.integers(100, 170),
                       "hypertension": rng.choice(["yes", "no"]),
                       "diabetes": rng.choice(["yes", "no"]), "lab_date": "2026-12-01"}
            for key, low, high in (("glucose", 4, 9), ("triglycerides", 0.5, 4), ("hdl", 0.7, 2)):
                if rng.random() < 0.5:
                    patient[key] = rng.uniform(low, high)
            result = assess_patient(self.model, patient, TODAY)
            p = self.model.predict_proba(check_patient(patient, TODAY)[0])[0]
            self.assertEqual(result["status"] == "meets_criteria", p == 1)
            self.assertEqual(result["status"] == "does_not_meet_criteria", p == 0)

    def test_calibration_helps_and_survives_saving(self):
        y, p = self.df[cfg.TARGET], self.model.predict_proba(self.raw)
        self.assertLess(calibration_error(y, p), calibration_error(y, self.raw_p))
        settled = (self.raw_p == 0) | (self.raw_p == 1)
        np.testing.assert_array_equal(p[settled], self.raw_p[settled])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            self.model.save(path)
            loaded = CriteriaModel.load(path)
            np.testing.assert_array_equal(loaded.predict_proba(self.raw), p)
            self.assertEqual(loaded.cutoff, 0.2)


if __name__ == "__main__":
    unittest.main()
