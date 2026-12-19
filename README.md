# MetS Prediction Model

Detects metabolic syndrome (MetS) with a Bayesian network, and estimates the risk when lab tests are missing.

MetS is diagnosed when at least 3 of 5 criteria are met: high waist, high blood pressure, high fasting glucose, high triglycerides and low HDL. The network has the same shape. A known value settles its criterion exactly. A missing lab result is estimated from the patient's other values.

## Results

Test data: 7,827 patients the model was never fitted on, scored once.

| Labs the patient has | Cases found | Accuracy | ROC AUC |
|---|---|---|---|
| None | 90% | 84.6% | 0.942 |
| Fasting glucose | 92% | 85.3% | 0.952 |
| Triglycerides + HDL | 93% | 97.6% | 0.994 |
| All three | 100% | 100% | 1.000 |

With all three labs, the network applies the diagnostic rule, so 100% is expected. Its predictive value is in the rows above it. See [docs/PIPELINE.md](docs/PIPELINE.md) for the full design and results.

## Install

Python 3.12.

```
pip install -r requirements.txt           # to make predictions: numpy and pandas
pip install -r requirements-train.txt     # to train and run the tests as well
```

## Check a patient

```
python predict.py                         asks for each value
python predict.py examples/patient.json   reads them from a file
```

Gender, age, waist, blood pressure, and history of hypertension, diabetes and fatty liver are required. Fasting glucose, triglycerides, HDL, uric acid and GGT may be left blank. Values must be real measurements, not guesses.

The result is one of:

| Status | Meaning |
|---|---|
| `meets_criteria` | The known values prove MetS |
| `does_not_meet_criteria` | The known values rule it out |
| `higher_risk` | Not proven either way; the risk is high enough to get the missing tests |
| `lower_risk` | Lower risk, but not ruled out without the missing tests |

From Python:

```python
from mets import config
from mets.model import CriteriaModel
from mets.patient import assess_patient

model = CriteriaModel.load(config.MODEL_PATH)
result = assess_patient(model, {"gender": "male", "age": 52, ...})
```

[docs/APP_INTEGRATION.md](docs/APP_INTEGRATION.md) shows how the web app uses it.

## Train

```
python train.py features    choose the features (about 20 minutes)
python train.py baselines   score ordinary Bayesian networks, for comparison
python train.py model       build the main model and save models/final.json (about 5 minutes)
python train.py test        score the test data; runs only once
```

Training is repeatable: the same data gives the same model. Results are written to `outputs/`.

## Test

```
python -m unittest discover tests
```

## Folders

| Folder | Contents |
|---|---|
| `data/` | The dataset |
| `src/mets/` | Prediction code. Needs only numpy and pandas |
| `src/mets/training/` | Training and evaluation code |
| `models/final.json` | The trained model |
| `outputs/` | Reports from each training stage |
| `tests/` | Tests |
| `docs/` | Design, results and web app integration |
| `examples/` | An example patient |
| `notebooks/` | The original notebook, kept for reference |
| `src/Bayesian_Model/` | The original model, still used by the web app until it moves to this one |

This is a screening aid. It does not replace a doctor's diagnosis.
