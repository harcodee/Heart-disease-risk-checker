"""
FastAPI server for Heart Disease Prediction.
Reuses all logic from heart_disease_predictor.py.
"""

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from heart_disease_predictor import (
    load_model,
    predict_risk,
    adjust_for_lifestyle,
    classify_risk,
    infer_disease,
    generate_reasons,
)

# ──────────────────────────────────────────────
# MODEL STARTUP
# ──────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(__file__), "heart_model.pkl")
model = load_model(MODEL_PATH)


# ──────────────────────────────────────────────
# REQUEST / RESPONSE SCHEMAS
# ──────────────────────────────────────────────

class PredictionRequest(BaseModel):
    age: int = Field(..., ge=1, le=120, description="Patient age in years")
    sex: int = Field(..., ge=0, le=1, description="0 = Female, 1 = Male")
    chest_pain_type: int = Field(..., ge=1, le=4, description="Chest pain type (1–4)")
    resting_blood_pressure: int = Field(..., ge=50, le=250, description="Resting BP in mm Hg")
    serum_cholesterol: int = Field(..., ge=100, le=600, description="Cholesterol in mg/dl")
    fasting_blood_sugar: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 (0/1)")
    resting_ecg: int = Field(..., ge=0, le=2, description="Resting ECG result (0–2)")
    max_heart_rate: int = Field(..., ge=50, le=250, description="Max heart rate achieved")
    exercise_induced_angina: int = Field(..., ge=0, le=1, description="Exercise-induced angina (0/1)")
    st_depression: float = Field(..., ge=0.0, description="ST depression (oldpeak)")
    st_slope: int = Field(..., ge=1, le=3, description="ST slope (1–3)")
    number_of_major_vessels: int = Field(..., ge=0, le=3, description="Major vessels colored by fluoroscopy (0–3)")
    thalassemia: int = Field(..., description="3 = Normal, 6 = Fixed defect, 7 = Reversible defect")
    smoking_status: int = Field(..., ge=0, le=1, description="Smoking (0 = No, 1 = Yes)")
    diabetes: int = Field(..., ge=0, le=1, description="Diabetes (0 = No, 1 = Yes)")


class PredictionResponse(BaseModel):
    risk_score: float
    risk_level: str
    has_disease: int
    condition: str | None
    reasons: list[str]


# ──────────────────────────────────────────────
# FASTAPI APP
# ──────────────────────────────────────────────

app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predicts heart disease risk using a trained ML model with rule-based post-processing.",
    version="1.0.0",
)


@app.get("/")
def root():
    return {"status": "ok", "message": "Heart Disease Prediction API is running."}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Accept patient data and return a structured heart disease risk prediction."""

    try:
        # Convert request to the dict format expected by predictor functions
        data = request.model_dump()

        # 1. Raw model prediction
        raw_probability = predict_risk(model, data)

        # 2. Lifestyle adjustment
        adjusted_probability = adjust_for_lifestyle(raw_probability, data)

        # 3. Binary decision + risk level
        disease_present, risk_level = classify_risk(adjusted_probability)

        # 4. Rule-based disease classification
        condition = infer_disease(data) if disease_present else None

        # 5. Contributing factors
        reasons = generate_reasons(data)

        return PredictionResponse(
            risk_score=round(float(adjusted_probability), 4),
            risk_level=risk_level,
            has_disease=1 if disease_present else 0,
            condition=condition,
            reasons=reasons,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
