from pydantic import BaseModel
from fastapi import FastAPI
import pandas as pd
import joblib
from schemas import CreditRiskInput
#loading saved pipeline and feature names

pipeline = joblib.load(
    "../models/credit_risk_pipeline.pkl"
)

feature_names = joblib.load(
    "../models/feature_names.pkl"
)

default_values = joblib.load(
    "../models/default_values.pkl"
)

app = FastAPI(
    title="Explainable Credit Risk API",
    version="1.0"
)

def risk_band(pd_score):

    if pd_score < 0.20:
        return "Low Risk"

    elif pd_score < 0.50:
        return "Medium Risk"

    return "High Risk"

def lending_decision(pd_score):

    if pd_score < 0.25:
        return "Approve"

    return "Reject"

def explain_prediction(data):

    reasons = []

    # Grade
    if data["grade"] in ["D", "E", "F", "G"]:
        reasons.append("High Risk Grade")

    elif data["grade"] == "C":
        reasons.append("Moderate Risk Grade")

    # DTI
    if data["dti"] > 30:
        reasons.append("High Debt-to-Income Ratio")

    elif data["dti"] > 20:
        reasons.append("Moderate Debt-to-Income Ratio")

    # Interest Rate
    if data["int_rate"] > 18:
        reasons.append("High Interest Rate")

    elif data["int_rate"] > 12:
        reasons.append("Moderate Interest Rate")

    # Income
    if data["annual_inc"] < 40000:
        reasons.append("Low Annual Income")

    # Loan Amount
    if data["loan_amnt"] > 50000:
        reasons.append("Large Loan Amount")

    # Term
    if data["term"] == "60 months":
        reasons.append("Long Loan Duration")

    return reasons[:3]

@app.get("/")
def home():

    return {
        "message":
        "Credit Risk Prediction API Running"
    }

##prediction endpoint
'''@app.post("/predict")
def predict(data: CreditRiskInput):

    try:
        user_input = data.model_dump()

        full_input = default_values.copy()
        full_input.update(user_input)

        input_df = pd.DataFrame([full_input])

        input_df = input_df[feature_names]

        pd_score = float(
            pipeline.predict_proba(input_df)[:, 1][0]
        )

        return {
            "probability_of_default": round(pd_score, 4),
            "risk_band": risk_band(pd_score),
            "decision": lending_decision(pd_score)
        }

    except Exception as e:
        return {
            "error": str(e)
        }'''
    
@app.post("/predict_explain")
def predict_explain(data: CreditRiskInput):

    user_input = data.model_dump()

    full_input = default_values.copy()

    full_input.update(user_input)

    input_df = pd.DataFrame([full_input])

    input_df = input_df[feature_names]

    pd_score = float(
        pipeline.predict_proba(
            input_df
        )[:, 1][0]
    )

    explanations = explain_prediction(
        user_input
    )

    return {

        "probability_of_default":
            round(pd_score, 4),

        "risk_band":
            risk_band(pd_score),

        "decision":
            lending_decision(pd_score),

        "top_risk_factors":
            explanations
    }    