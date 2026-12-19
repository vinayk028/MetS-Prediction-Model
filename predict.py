"""Check one patient for metabolic syndrome.

    python predict.py                 asks for each value
    python predict.py patient.json    reads them from a file (see examples/patient.json)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from mets import config as cfg
from mets.model import CriteriaModel
from mets.patient import FIELDS, LAB_FIELDS, UNCERTAIN, InvalidPatient, assess_patient


def ask():
    print("Enter real measurements only. "
          "If you have not had a lab test, press Enter to leave it blank.\n")
    patient = {"gender": input("Gender (male/female): ")}
    for f in FIELDS:
        extra = " (yes/no)" if f.yes_no else "" if f.required else " [blank if not tested]"
        patient[f.key] = input(f"{f.label}{extra}: ")
    if any(patient[f.key].strip() for f in LAB_FIELDS):
        patient["lab_date"] = input("Date of the lab tests (YYYY-MM-DD): ")
    answer = input("\nAre all these values from real measurements or lab reports, "
                   "not guesses? (yes/no): ")
    patient["values_confirmed"] = answer.strip().lower() == "yes"
    return patient


def show(result):
    print(f"\n{result['message']}")
    if result["status"] in UNCERTAIN:
        print(f"Estimated chance of metabolic syndrome: {result['probability']:.0%}")
    print("\nCriteria:")
    for name, state in result["criteria"].items():
        print(f"  {name:22s} {state}")
    if result["main_factors"]:
        print("\nWhat moves this estimate most:")
        for f in result["main_factors"]:
            print(f"  {f['factor']}: {f['effect']}")
    for warning in result["warnings"]:
        print(f"\nWarning: {warning}")
    print(f"\n{result['note']}")


def main():
    try:
        if len(sys.argv) > 1:
            with open(sys.argv[1], encoding="utf-8") as f:
                patient = json.load(f)
        else:
            patient = ask()
        show(assess_patient(CriteriaModel.load(cfg.MODEL_PATH), patient))
    except InvalidPatient as e:
        print("\nPlease correct the following:")
        for problem in e.problems:
            print(f"  - {problem}")
        sys.exit(1)


if __name__ == "__main__":
    main()
