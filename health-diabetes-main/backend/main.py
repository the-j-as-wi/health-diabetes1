# backend/main.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .schemas import DiabetesInput, DiabetesPrediction
import joblib
import numpy as np
import os

app = FastAPI(
    title="Diabetes Risk Insights API",
    description="Educational API for diabetes risk (NOT medical advice)",
    version="1.0.0"
)

# CORS - allow frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # you can restrict later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
model = joblib.load(MODEL_PATH)

@app.get("/")
def read_root():
    return {
        "message": "Diabetes Risk Insights API running",
        "note": "For educational use only, not medical advice."
    }

@app.post("/predict", response_model=DiabetesPrediction)
def predict_diabetes(input_data: DiabetesInput):
    # Convert input to model format (order matters)
    features = np.array([[
        input_data.Pregnancies,
        input_data.Glucose,
        input_data.BloodPressure,
        input_data.SkinThickness,
        input_data.Insulin,
        input_data.BMI,
        input_data.DiabetesPedigreeFunction,
        input_data.Age
    ]])

    prob = float(model.predict_proba(features)[0][1])  # probability of diabetes (class 1)

    # Turn probability into label
    if prob < 0.3:
        label = "Low (for learning only)"
    elif prob < 0.6:
        label = "Moderate (for learning only)"
    else:
        label = "High (for learning only)"

    # Simple explanation (just heuristic, not real interpretability)
    explanation_parts = []
    if input_data.Glucose > 140:
        explanation_parts.append("higher glucose level")
    if input_data.BMI > 30:
        explanation_parts.append("higher BMI (possible obesity)")
    if input_data.Age > 45:
        explanation_parts.append("higher age")
    if input_data.BloodPressure > 90:
        explanation_parts.append("elevated blood pressure")

    if explanation_parts:
        explanation = (
            "Based on the model and the presence of: "
            + ", ".join(explanation_parts)
            + ", the estimated learning-only risk is "
            + label
            + ". This is NOT a diagnosis."
        )
    else:
        explanation = (
            "The model estimated a "
            + label
            + " of diabetes for learning purposes. "
              "Values entered do not strongly match classic risk patterns, "
              "but this is still NOT a medical tool."
        )

    return DiabetesPrediction(
        risk_label=label,
        probability=prob,
        explanation=explanation,
    )
