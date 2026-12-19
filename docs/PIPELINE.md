# Metabolic Syndrome Detection with a Bayesian Network

**Goal:** tell a patient correctly whether they meet the criteria for metabolic syndrome (MetS), and estimate their risk when some lab tests are missing.

**Scope:** this covers prediction. The risk score and the diet and exercise recommendations come afterwards.

## 1. Status

| Step | Status |
|---|---|
| Clean data, split, select features | Done |
| Bayesian network shaped like the diagnosis, links optimised by the genetic algorithm | Done |
| Calibrate percentages, set the cutoff | Done |
| Final test (run once) | Done |
| Prediction for a new patient | Done |
| Risk score and recommendations | Not started |

## 2. Final results

Test data: 7,827 patients the model had never been fitted on, 1,154 with MetS. Scored once.

| Labs the patient has | Cases found | Flagged patients who have MetS | Accuracy | ROC AUC |
|---|---|---|---|---|
| None | 90% | 49% | 84.6% | 0.942 |
| Fasting glucose | 92% | 50% | 85.3% | 0.952 |
| Triglycerides + HDL | 93% | 91% | 97.6% | 0.994 |
| **All three** | **100%** | **100%** | **100%** | **1.000** |

These use the "higher risk" cutoff of 14%, chosen on validation data to find about 90% of cases. With a 50% cutoff, accuracy without labs is 90.8%, but only 65% of cases are found. The table assumes uric acid and GGT are known where recorded; without them and without labs, ROC AUC is 0.936.

## 3. The network

MetS is diagnosed when at least 3 of 5 criteria are met. The network has the same shape.

```mermaid
flowchart LR
    W["Waist, gender"] --> C1["High waist"]
    B["Blood pressure,<br/>past hypertension"] --> C2["High blood pressure"]
    G["Glucose,<br/>past diabetes"] --> C3["High glucose"]
    T["Triglycerides"] --> C4["High triglycerides"]
    H["HDL"] --> C5["Low HDL"]
    C1 --> M{"At least<br/>3 of 5?"}
    C2 --> M
    C3 --> M
    C4 --> M
    C5 --> M
    M --> R(["MetS"])
    O["Waist, BP, age, gender, history,<br/>uric acid, GGT"] -. "estimate a missing lab" .-> C3
    O -.-> C4
    O -.-> C5
```

| Criterion | Met when |
|---|---|
| Waist | 90 cm or more (men), 85 cm or more (women) |
| Blood pressure | systolic 130+ or diastolic 85+ mmHg, or past hypertension |
| Glucose | 6.1 mmol/L or more, or past diabetes |
| Triglycerides | 1.7 mmol/L or more |
| HDL | below 1.04 mmol/L |

- **Known values** settle their criterion exactly.
- **Missing labs** are estimated from the patient's other values by exact Bayesian network inference.
- **The cutoffs were recovered from the training data.** Starting from each measurement's median, the search found all seven with no wrong labels.
- **The genetic algorithm** chose the links between the basic features, scored by how well MetS is predicted with labs hidden. It tied with a simple step-by-step search.

## 4. Training

```mermaid
flowchart TD
    A["39,134 patients"] --> B["Clean, correct the gender label,<br/>split 60 / 20 / 20"]
    B --> C["Learn the criteria cutoffs<br/>(training)"]
    C --> D["Genetic algorithm chooses the links<br/>(training folds)"]
    D --> E["Learn the probabilities<br/>(training)"]
    E --> F["Calibrate for each set of known labs<br/>(training folds)"]
    F --> G["Set the higher-risk cutoff<br/>(validation)"]
    G --> H["Final test, once<br/>(test)"]
    H --> I[("models/final.json")]
```

**Calibration** makes the percentages meaningful. With no labs, the average gap between predicted and actual risk fell from 4.9 to 1.3 percentage points on validation data.

## 5. Predicting for a patient

```mermaid
flowchart TD
    A["Patient's values"] --> B{"Confirmed as real<br/>measurements, and valid?"}
    B -- No --> C["Explain every problem"]
    B -- Yes --> D{"Do the known values<br/>settle the diagnosis?"}
    D -- Yes --> E["Meets / does not meet<br/>the criteria"]
    D -- No --> F{"Risk 14% or more?"}
    F -- Yes --> G["Higher risk:<br/>get the missing tests"]
    F -- No --> H["Lower risk, but not ruled out:<br/>tests needed to be sure"]
```

- **Required:** gender, age, waist, blood pressure, and history of hypertension, diabetes and fatty liver.
- **May be blank:** fasting glucose, triglycerides, HDL, uric acid, GGT.
- **No guesses:** the patient must confirm the values are real. Impossible values are rejected, likely unit mistakes are explained, and old lab results trigger a warning.
- **A firm answer is given only when the known values prove it.**

```
python predict.py                         asks for each value
python predict.py examples/patient.json     reads them from a file
```

## 6. How the design was reached

ROC AUC on validation data, without glucose or lipid results:

| Model | ROC AUC |
|---|---|
| Hill climbing (original method, data leaks fixed) | 0.925 |
| Tree-augmented naive Bayes | 0.939 |
| **Genetic algorithm, network shaped like the diagnosis** | **0.944** |
| XGBoost (reference) | 0.942 |

In an earlier experiment, not part of the current code, a tree-augmented network with all labs reached 97.6% validation accuracy and XGBoost 99.6 to 99.9%, depending on settings. The final network reaches 100%.

**Fixed from the original notebook:** 76% of patients dropped for missing values; the network scored on its own training data; glucose, triglycerides and HDL left out of the network; every number treated as its own category; a different answer on each run; an autoencoder that was trained but never used.

## 7. What to state in a paper

- **Full-lab accuracy is not a discovery.** The dataset's MetS label follows the diagnostic rule exactly, so 100% means the network applies the rule correctly. The contribution is performance when labs are missing.
- **The genetic algorithm matched a simpler search.** Most of the improvement came from the shape of the network.
- **The gender column is mislabelled in the dataset.** The header says 0 = female, 1 = male, but group 1 has lower hemoglobin (129 vs 152 g/L), creatinine (61 vs 80 umol/L) and waist (75 vs 87 cm), and 0.2% of it smokes against 12%. The values are treated as 0 = male, 1 = female. Confirm this with the dataset's authors if possible.
- **Early exploration used all rows,** before the split existed. The final model was fitted, chosen and calibrated on training and validation data only.
- **This is detection and screening.** There is no follow-up data, so it cannot predict who will develop MetS later.
- **All data comes from one source.** Use in another population needs its own validation.

## 8. Code

| File | Purpose |
|---|---|
| `train.py` | Runs one stage: `features`, `baselines`, `model` or `test` |
| `predict.py` | Checks one patient |
| **`src/mets/`** | **Prediction. Needs only numpy and pandas** |
| `config.py` | Column names, ranges and cutoffs |
| `criteria.py` | The five criteria |
| `network.py` | Bayesian network: probabilities and exact inference |
| `model.py` | The main model, save and load |
| `patient.py` | Input checks and the patient's result |
| **`src/mets/training/`** | **Training and evaluation** |
| `settings.py` | Paths, splits and search settings |
| `data.py` | Loads, cleans and splits the data |
| `features.py` | Correlation filter and genetic algorithm for features |
| `cutoffs.py` | Recovers the cutoffs from the data |
| `link_search.py` | Genetic algorithm and simple search for links |
| `calibration.py` | Corrects the percentages |
| `baselines.py` | Ordinary Bayesian networks, for comparison |
| `evaluate.py`, `stages.py` | Metrics; the stages that `train.py` runs |
| `models/final.json` | The model used for predictions |
| `tests/` | Run with `python -m unittest discover tests` |

| Output | Contents |
|---|---|
| `outputs/features/` | Chosen features and their validation scores |
| `outputs/baselines/` | Ordinary Bayesian networks and XGBoost on the same features |
| `outputs/model/structure_search.json` | Learned cutoffs, candidate networks and how the winner was chosen |
| `outputs/model/structure_report.csv` | Every candidate network for each set of known labs |
| `outputs/model/validation_report.csv` | Before and after calibration, with both cutoffs |
| `outputs/model/test_report.csv` | The one test result |

To rebuild the final model: `python train.py model`. Training is repeatable: `train.py` fixes Python's hash seed, because pgmpy breaks ties in set order, which otherwise changes between runs.
