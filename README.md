# Explainable Credit Risk Assessment System

An end-to-end Machine Learning project that predicts the **Probability of Default (PD)** for loan applicants using the Lending Club dataset and provides risk-based lending decisions through a FastAPI API.

## Key Highlights

* Built a credit risk prediction pipeline using **Logistic Regression and CatBoost**
* Detected and removed **target leakage** using SHAP explainability
* Improved default detection through **threshold optimization**
* Performed **probability calibration** for reliable risk estimates
* Deployed the model using **FastAPI** with interactive Swagger documentation

## Model Performance

| Metric   | Value |
| -------- | ----- |
| ROC-AUC  | 0.71  |
| Recall   | 0.52  |
| Accuracy | 0.71  |

## Top Risk Drivers

* Loan Grade
* Loan Term
* Interest Rate
* Debt-to-Income Ratio (DTI)
* Credit Limits
* Home Ownership

## API Input

```json
{
  "loan_amnt": 10000,
  "term": "36 months",
  "grade": "B",
  "int_rate": 12.5,
  "annual_inc": 70000,
  "dti": 18
}
```

## API Output

```json
{
  "probability_of_default": 0.2143,
  "risk_band": "Medium Risk",
  "decision": "Approve",
  "top_risk_factors": [
    "Moderate Risk Grade",
    "High Debt-to-Income Ratio",
    "High Interest Rate"
  ]
}

```

## Tech Stack

Python • Pandas • Scikit-Learn • CatBoost • SHAP • FastAPI • Pydantic • Joblib

## Run Locally

```bash
pip install -r requirements.txt
cd api
uvicorn app:app --reload
```

Swagger Docs:

```text
http://127.0.0.1:8000/docs
```

## Project Structure

```text
api/           # FastAPI application
models/        # Trained model artifacts
notebooks/     # EDA, Training, Explainability
```
