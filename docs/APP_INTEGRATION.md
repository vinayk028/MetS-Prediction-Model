# Connecting the model to the web app

How the web app sends a patient's values to the Bayesian network, what it gets back, and how it moves on to severity.

**In short:**

- The app asks the network whether the patient has metabolic syndrome (MetS).
- The network answers with a **status**: proven, ruled out, or a risk when labs are missing.
- Once MetS is confirmed with all three labs, the app calculates **severity** from the network's step 1 percentage and the cMetS_S score.
- The Python service and the Node server must change **together**. The new service returns a status and more fields, not just one probability.

## 1. The flow

```mermaid
flowchart TD
    A["Step 1: basics<br/>age, gender, waist, BP, history"] --> B["Bayesian network"]
    B --> C{"status"}
    C -- "meets_criteria" --> L2["Step 2: all 3 labs<br/>needed for severity"]
    C -- "higher_risk" --> L["Step 2: labs<br/>glucose, triglycerides, HDL"]
    C -- "lower_risk" --> LR["Lower risk, but not ruled out<br/>option to add labs"]
    LR -. "adds labs" .-> L
    L --> M["Bayesian network again,<br/>basics + labs"]
    L2 --> M
    M --> D{"status"}
    D -- "meets_criteria and all 3 labs" --> S["Severity<br/>Low / Medium / High"]
    D -- "does_not_meet_criteria" --> N["Metabolic syndrome: not found"]
    D -- "a lab is still missing" --> R["Show the risk and<br/>the missing tests. No severity"]
    S --> P["Plan, report, save"]
```

Step 1 can never return `does_not_meet_criteria`. Ruling MetS out needs lab results.

## 2. Inputs to send

`POST /predict` on the Python service, as JSON:

| Field | Type | Required | Notes |
|---|---|---|---|
| `age` | number | Yes | 18 to 110 |
| `gender` | `"Men"` or `"Women"` | Yes | Changes the waist limit |
| `waistCircumference` | number, cm | Yes | 50 to 200 |
| `systolicBP` | number, mmHg | Yes | 60 to 260 |
| `diastolicBP` | number, mmHg | Yes | 30 to 160, below systolic |
| `hypertension` | true / false | Yes | Ever diagnosed |
| `diabetes` | true / false | Yes | Ever diagnosed |
| `fattyLiver` | true / false | Yes | Ever diagnosed |
| `valuesConfirmed` | `true` | Yes | The patient confirms the values are real, not guesses |
| `fpg` | number, mg/dL, or null | No | Fasting glucose |
| `triglyceride` | number, mg/dL, or null | No | |
| `hdlCholesterol` | number, mg/dL, or null | No | |
| `labDate` | `"YYYY-MM-DD"` | If any lab is given | A warning comes back if it is over 180 days old |

- Send `null` for a test the patient has not had. **Never send a default value.**
- The service converts mg/dL to the model's mmol/L. It divides by 18 for glucose, 88.2 for triglycerides and 38.46 for HDL, so 110, 150 and 40 mg/dL land exactly on the model's limits.

**Example, step 2:**

```json
{
  "age": 52, "gender": "Men", "waistCircumference": 94,
  "systolicBP": 138, "diastolicBP": 88,
  "hypertension": false, "diabetes": false, "fattyLiver": true,
  "fpg": 105, "triglyceride": 190, "hdlCholesterol": 44,
  "labDate": "2026-12-01", "valuesConfirmed": true
}
```

## 3. Output you get back

```json
{
  "status": "meets_criteria",
  "hasMetabolicSyndrome": true,
  "probability": 1.0,
  "basicProbability": 0.678,
  "message": "Meets the criteria for metabolic syndrome (3 met, 3 needed). Please see a doctor.",
  "criteria": {
    "high waist": "met", "high blood pressure": "met", "high glucose": "not met",
    "high triglycerides": "met", "low HDL": "not met"
  },
  "missingTests": [],
  "mainFactors": [],
  "warnings": [],
  "note": "This is a screening aid and does not replace a doctor's diagnosis."
}
```

| Field | Use it for |
|---|---|
| `status` | Deciding which screen to show (table below) |
| `hasMetabolicSyndrome` | `true`, `false`, or `null` when it is not certain |
| `probability` | The chance to display while the result is uncertain |
| `basicProbability` | **Severity only.** The percentage from the basics, ignoring labs |
| `message` | A sentence ready to show the patient |
| `criteria` | The five markers: `met`, `not met` or `unknown` |
| `missingTests` | Which tests to ask for |
| `mainFactors` | Why the risk is high or low, when uncertain |
| `warnings` | Such as old lab results |
| `note` | The disclaimer to show with every result |

| `status` | Show | Next |
|---|---|---|
| `meets_criteria` | "Metabolic syndrome: confirmed" | Severity, once all 3 labs are in |
| `does_not_meet_criteria` | "Metabolic syndrome: not found" | General healthy plan |
| `higher_risk` | "Higher risk: 68%" and the missing tests | Ask for labs |
| `lower_risk` | "Lower risk, but not ruled out" and the missing tests | Offer to add labs |

**Invalid values** return HTTP 400. Show each line of `problems` to the patient:

```json
{ "error": "Invalid values", "problems": ["Waist (cm) is required."] }
```

## 4. Moving to severity

Calculate severity only when **`status` is `meets_criteria` and all three labs are present**.

```
severity = basicProbability + cMetS_S score        (kept between 0 and 0.99)

up to 0.30  -> Low Severity
up to 0.60  -> Medium Severity
above 0.60  -> High Severity
```

- **Use `basicProbability`, not `probability`.** After the labs, `probability` is 1.0 for every confirmed patient, which would make 99.8% of them High. With `basicProbability`, validation patients split into 14% Low, 25% Medium and 61% High.
- The cMetS_S formula and the limits stay as they are in `metsService.js`. It takes the labs in mg/dL.

**Example, the patient above:** 0.678 + 0.020 = **0.698, High Severity**.

**On the results page, show them separately:**

> Metabolic syndrome: **Confirmed**
> Severity: **High**

Do not show `basicProbability` beside "Confirmed". "68%" next to "confirmed" would look like a contradiction.

## 5. Changes in the app

### A. Python service: `server/src/services/prediction/`

**1. `prediction_service.py`:** replace it with this. It was tested with every case in section 7, inside the app's own Python environment (numpy 1.26.4, pandas 2.2.2, Flask 3.0.0, flask-cors 4.0.0).

```python
"""Prediction service: patient values in, MetS result out."""
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

MODEL_REPO = Path(os.getenv("MODEL_REPO") or Path(__file__).resolve().parents[4] / "PredictionModel")
sys.path.insert(0, str(MODEL_REPO / "src"))
from mets import config as cfg
from mets.model import CriteriaModel
from mets.patient import MG_DL_PER_MMOL_L, InvalidPatient, assess_patient

app = Flask(__name__)
CORS(app)
model = CriteriaModel.load(cfg.MODEL_PATH)

BASICS = {"age": "age", "gender": "gender", "waistCircumference": "waist",
          "systolicBP": "systolic", "diastolicBP": "diastolic",
          "hypertension": "hypertension", "diabetes": "diabetes", "fattyLiver": "fatty_liver"}
LABS = {"fpg": "glucose", "triglyceride": "triglycerides", "hdlCholesterol": "hdl"}  # in mg/dL
GENDERS = {"Men": "male", "Women": "female"}


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": True})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    basics = {ours: data.get(theirs) for theirs, ours in BASICS.items()}
    basics["gender"] = GENDERS.get(data.get("gender"))
    basics["values_confirmed"] = data.get("valuesConfirmed")
    try:
        labs = {ours: float(data[theirs]) / MG_DL_PER_MMOL_L[ours] for theirs, ours in LABS.items()
                if data.get(theirs) not in (None, "")}
        result = assess_patient(model, {**basics, **labs, "lab_date": data.get("labDate")})
        before_labs = assess_patient(model, basics)
    except InvalidPatient as e:
        return jsonify({"error": "Invalid values", "problems": e.problems}), 400
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid values", "problems": ["Lab results must be numbers."]}), 400
    return jsonify({
        "status": result["status"],
        "hasMetabolicSyndrome": {"meets_criteria": True, "does_not_meet_criteria": False}.get(
            result["status"]),
        "probability": result["probability"],
        "basicProbability": before_labs["probability"],
        "message": result["message"],
        "criteria": result["criteria"],
        "missingTests": result["missing_tests"],
        "mainFactors": result["main_factors"],
        "warnings": result["warnings"],
        "note": result["note"],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5001)))
```

**2. `requirements.txt`:** remove `pgmpy`. The model needs only numpy and pandas, which are already listed.

**3. `Dockerfile`:** copy only the two folders the model needs, and point to the model repository instead of the old `.pkl` file:

```dockerfile
# Before
COPY PredictionModel ./PredictionModel
ENV MODEL_PATH=/app/PredictionModel/src/Bayesian_Model/Bayesian_Prediction_Model.pkl

# After
COPY PredictionModel/src/mets ./PredictionModel/src/mets
COPY PredictionModel/models ./PredictionModel/models
ENV MODEL_REPO=/app/PredictionModel
```

This keeps the dataset (8 MB) out of the image. The code also runs on the image's Python 3.11.

**4. `docker-compose.yml`:** under `prediction-service`, replace the `MODEL_PATH` line with `MODEL_REPO: /app/PredictionModel`.

**5. Railway:** no change to `railway.toml` or `Procfile`. The start command and `/health` check stay the same. If the Railway service has a `MODEL_PATH` variable, delete it. Add `MODEL_REPO` only if the model repository is not at `PredictionModel/` beside `server/`.

### B. Node server: `server/src/`

1. **`metsService.js`**
   - Delete `METS_THRESHOLD`. The model's `status` decides now.
   - `predictWithBayesianNetwork` returns the whole response. On HTTP 400, pass `problems` on to the client.
   - Keep `calculateSeverityScore`, `calculateFinalSeverity` and `classifySeverity`.
2. **`metsController.js`, `predict`:** send every field in section 2. Pass missing values as `null`. Remove `parseInt` and `fattyLiver ? 1 : 0`, which turn blanks into `NaN` or "no".
3. **`metsController.js`, `severity`:** ask the model again instead of trusting a probability sent by the browser:

```js
const severity = async (req, res) => {
    const { fpg, triglyceride, hdlCholesterol, gender, age, systolicBP, waistCircumference } = req.body;
    if (!fpg || !triglyceride || !hdlCholesterol) {
        return res.status(400).json({ error: 'All three blood tests are needed for severity' });
    }
    const result = await metsService.predictWithBayesianNetwork(req.body);
    if (result.status !== 'meets_criteria') {
        return res.status(409).json({ error: 'Severity is only calculated once metabolic syndrome is confirmed' });
    }
    const score = metsService.calculateSeverityScore(
        gender, Number(age), Number(systolicBP), Number(waistCircumference),
        Number(fpg), Number(triglyceride), Number(hdlCholesterol));
    const value = metsService.calculateFinalSeverity(result.basicProbability, score);
    res.json({ severity: value, riskLevel: metsService.classifySeverity(value) });
};
```

4. **`User.js` and `authController.js`:** save `status` with each assessment. Leave `severity` and `riskLevel` empty when MetS is not confirmed. Older records have no `status`, so the dashboard must handle that.

### C. Client: `client/src/`

1. **`types.ts`:** add the fields from section 3. Measurements become `number | null`. Add `valuesConfirmed` and `labDate`.
2. **`assessmentStore.ts`**
   - Start every measurement empty, not at 120/80, 75, 50, 150 and 90.
   - Call `predict` after step 1, and again after step 2 with the labs.
   - Call severity only under the rule in section 4.
   - Stop saving "Low Severity" for people who are not confirmed.
3. **`Assessment.tsx` and `MeasureField.tsx`**
   - Ask yes or no for each diagnosis, so nothing is assumed.
   - Let the lab fields stay blank, and add the lab date.
   - Add the checkbox: "These values are real measurements or lab results, not guesses."
   - Widen the lab limits, so real results are not changed to fit: glucose 40 to 600, triglycerides 20 to 2000, HDL 10 to 150 mg/dL. Show an error instead of moving a value to the nearest limit.
   - Replace "Good news" with "Lower risk, but not ruled out" for `lower_risk`.
4. **`factors.ts` and `markers.ts`:** use the model's limits, or the page can contradict the result:

| Marker | App now | Model |
|---|---|---|
| Waist, men / women | 102 / 88 cm | **90 / 85 cm** |
| Fasting glucose | 100 mg/dL | **110 mg/dL** |
| HDL, men / women | below 40 / 50 mg/dL | **below 40 mg/dL for both** |
| Triglycerides | 150 mg/dL | 150 mg/dL |
| Blood pressure | 130 / 85 | 130 / 85 |

5. **Dashboard:** two separate lines, "Metabolic syndrome" and "Severity".

### D. Report: `PdfReportService.java` and `AssessmentResults.java`

Add `status`. Print "Confirmed", "Not found" or the risk percentage, and print severity only when MetS is confirmed.

### E. Chat assistant: `chatService.js`

Give it `status`, so it does not describe a confirmed patient as "100% probability".

## 6. Order of work

1. Commit the model in this repository.
2. Create a new branch in the app.
3. Change the Python service (A). To test without pushing to GitHub, set `MODEL_REPO` to this repository's folder.
4. Change the Node server (B) in the same branch. The old Node code reads only `probability` and applies its own 65% threshold, so it must not run against the new service.
5. Change the client (C), then the report (D) and chat (E).
6. Run the checks in section 7.
7. Merge and push the model to `main`, then update the `PredictionModel` submodule in the app. The app takes the model from GitHub `main`, so a deployed app needs this step.
8. Once the deployed app uses the new model, delete `src/Bayesian_Model/` from this repository. **Done:** it was removed after the app moved to the new model. The original is still in commit `0101a97`, which the app's `main` branch pins until it takes the new model.

## 7. Checks before release

The example patient: male, 52, waist 94 cm, BP 138/88, fatty liver, no hypertension or diabetes.

| Case | Expected |
|---|---|
| Basics only | `higher_risk`, 0.678, three missing tests |
| Labs 105 / 190 / 44 (glucose / triglycerides / HDL) | `meets_criteria`, then severity 0.698, High |
| Labs 105 / 120 / 44 | `does_not_meet_criteria`, no severity |
| Glucose 105 only | `higher_risk`, 0.669, two missing tests, no severity |
| `valuesConfirmed` is false | HTTP 400 with the reason |
| Waist left empty | HTTP 400, "Waist (cm) is required." |
| A lab result that is not a number | HTTP 400, "Lab results must be numbers." |
| Glucose 109 / 110, triglycerides 149 / 150, HDL 39 / 40 mg/dL | The criterion changes exactly at 110, 150 and 40 |
| Severity requested without all labs | HTTP 400 |
| Severity requested when MetS is not confirmed | HTTP 409 |
| An old saved assessment without `status` | The dashboard still opens |

The first eight rows were checked against the service code above. The last three need the Node and client changes.

## 8. What the service uses from this repository

| Name | Where | What it is |
|---|---|---|
| `CriteriaModel.load(cfg.MODEL_PATH)` | `src/mets/model.py`, `src/mets/config.py` | Loads `models/final.json` |
| `assess_patient(model, patient)` | `src/mets/patient.py` | Checks the values and returns the result |
| `InvalidPatient` | `src/mets/patient.py` | Raised with a list of `problems` |
| `MG_DL_PER_MMOL_L` | `src/mets/patient.py` | The unit conversions in section 2 |

If any of these are renamed, update the service code above.
