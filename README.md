# ASD Screening Model

A machine-learning pipeline that estimates, from the ten AQ-10 questionnaire answers plus a few
basic details, whether a person might benefit from a professional autism assessment. It focuses on
getting the evaluation right: no data leakage, calibrated probabilities, explanations for each
prediction, and a check of how it performs across groups.

> **Not a diagnostic tool.** It is a screening aid only. Diagnosis requires a clinician.

## What it does

- Cleans the data and trains four models (logistic regression, random forest, XGBoost, random
  forest + SMOTE)
- Compares them fairly against the standard rule "item sum ≥ 6"
- Calibrates the probabilities and outputs one of three results: **low likelihood**,
  **inconclusive** or **refer for assessment**
- Explains predictions with SHAP and LIME
- Checks performance by gender, age and ethnicity

## Results

Tested on 160 held-out rows (32 positive).

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Item sum (no ML) | 0.897 | 0.602 |
| Logistic regression + calibration (selected) | 0.899 | 0.675 |

**The model does not clearly beat the simple questionnaire sum.** The difference is within the
statistical uncertainty of such a small test set. What the pipeline adds is calibrated
probabilities, an explicit "inconclusive" category, explanations, and an audit.

At its decision threshold the model catches 29 of 32 positives (sensitivity 0.91, specificity 0.73).
About a quarter of cases land in "inconclusive": the ten questions can't separate them.

An earlier version of this project reported about 93% accuracy. That was caused by data leakage
and has been fixed here.

## Limitations

- Labels come from a screening questionnaire, not clinical diagnoses.
- The data is self-selected and small (800 rows), and about 20% positive.
- Most positives are White-European, so results for other groups can't be trusted.
- Probabilities reflect this dataset, not the general population.

## Getting started

```bash
git clone https://github.com/<your-username>/asd-screening.git
cd asd-screening
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. Put your `train.csv` in the `data/` folder (it is not included in this repository).
2. Run `jupyter lab` and open `asd_screening.ipynb`, then run all cells.

## Using the trained model

```python
import joblib
from asd_screening import screen

art = joblib.load("models/asd_screening_artifact.joblib")
print(screen({
    "A1_Score": 1, "A2_Score": 0, "A3_Score": 1, "A4_Score": 1, "A5_Score": 0,
    "A6_Score": 1, "A7_Score": 1, "A8_Score": 0, "A9_Score": 0, "A10_Score": 0,
    "age": 22, "gender": "M", "jaundice": "no", "austim": "no",
}, art))
```

## Project structure

```
asd_screening.ipynb    training and evaluation
asd_screening/         reusable code (cleaning, validation, prediction)
tests/                 unit tests (run with: pytest)
data/                  put train.csv here
models/                saved model (generated)
```

## License

MIT. See [LICENSE](LICENSE).
