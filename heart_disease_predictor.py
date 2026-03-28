"""
Heart Disease Prediction Script
================================
Loads a trained heart disease model (.pkl) and predicts heart disease risk
based on user-provided clinical and lifestyle inputs.

Usage:
    python heart_disease_predictor.py

Requirements:
    - Python 3.7+
    - joblib, numpy (pip install joblib numpy)
    - A trained model file (heart_model.pkl) in the same directory
"""

import joblib
import numpy as np
import sys
import os


# ──────────────────────────────────────────────
# 1. MODEL LOADING
# ──────────────────────────────────────────────

def load_model(filename="heart_model.pkl"):
    """Load the trained model from a local .pkl file."""
    if not os.path.exists(filename):
        raise RuntimeError(f"Model file '{filename}' not found. "
                           "Place the .pkl file in the same directory as this script.")

    try:
        model = joblib.load(filename)
        print(f"\n[OK] Model loaded successfully from '{filename}'.")
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")


# ──────────────────────────────────────────────
# 2. INPUT COLLECTION
# ──────────────────────────────────────────────

def collect_user_input():
    """Collect all clinical and lifestyle inputs from the user via console."""

    print("\n" + "=" * 55)
    print("       HEART DISEASE RISK ASSESSMENT")
    print("=" * 55)
    print("\nPlease enter the following clinical parameters:\n")

    try:
        age = int(input("  Age (years)                          : "))
        sex = int(input("  Sex (0 = Female, 1 = Male)           : "))
        chest_pain_type = int(input("  Chest Pain Type (1–4)                : "))
        resting_bp = int(input("  Resting Blood Pressure (mm Hg)       : "))
        cholesterol = int(input("  Serum Cholesterol (mg/dl)            : "))
        fasting_bs = int(input("  Fasting Blood Sugar > 120 (0/1)      : "))
        resting_ecg = int(input("  Resting ECG (0–2)                    : "))
        max_hr = int(input("  Maximum Heart Rate Achieved          : "))
        exercise_angina = int(input("  Exercise-Induced Angina (0/1)        : "))
        st_depression = float(input("  ST Depression (oldpeak)              : "))
        st_slope = int(input("  ST Slope (1–3)                       : "))
        num_vessels = int(input("  Number of Major Vessels (0–3)        : "))
        thalassemia = int(input("  Thalassemia (3=Normal, 6=Fixed, 7=Reversible) : "))

        print("\n--- Lifestyle Factors ---\n")
        smoking = int(input("  Smoking Status (0 = No, 1 = Yes)     : "))
        diabetes = int(input("  Diabetes (0 = No, 1 = Yes)           : "))

    except ValueError:
        print("\n[ERROR] Invalid input. Please enter numeric values only.")
        sys.exit(1)

    data = {
        "age": age,
        "sex": sex,
        "chest_pain_type": chest_pain_type,
        "resting_blood_pressure": resting_bp,
        "serum_cholesterol": cholesterol,
        "fasting_blood_sugar": fasting_bs,
        "resting_ecg": resting_ecg,
        "max_heart_rate": max_hr,
        "exercise_induced_angina": exercise_angina,
        "st_depression": st_depression,
        "st_slope": st_slope,
        "number_of_major_vessels": num_vessels,
        "thalassemia": thalassemia,
        "smoking_status": smoking,
        "diabetes": diabetes,
    }

    return data


# ──────────────────────────────────────────────
# 3. MODEL PREDICTION
# ──────────────────────────────────────────────

def predict_risk(model, data):
    """
    Build the feature array in the exact order the model expects,
    run predict_proba, and return the raw probability of heart disease.
    """
    features = np.array([[
        data["age"],
        data["sex"],
        data["chest_pain_type"],
        data["resting_blood_pressure"],
        data["serum_cholesterol"],
        data["fasting_blood_sugar"],
        data["resting_ecg"],
        data["max_heart_rate"],
        data["exercise_induced_angina"],
        data["st_depression"],
        data["st_slope"],
        data["number_of_major_vessels"],
        data["thalassemia"],
    ]])

    probabilities = model.predict_proba(features)
    # Index 1 = probability of heart disease present
    risk_probability = probabilities[0][1]

    return risk_probability


# ──────────────────────────────────────────────
# 4. POST-PROCESSING (Lifestyle Adjustment)
# ──────────────────────────────────────────────

def adjust_for_lifestyle(probability, data):
    """Apply lifestyle-based adjustments to the raw model probability."""
    adjusted = probability

    if data["smoking_status"] == 1:
        adjusted += 0.05

    if data["diabetes"] == 1:
        adjusted += 0.07

    # Cap at 1.0
    adjusted = min(adjusted, 1.0)

    return adjusted


# ──────────────────────────────────────────────
# 5. BINARY DECISION
# ──────────────────────────────────────────────

def classify_risk(probability):
    """Return binary decision and risk level label."""
    disease_present = probability >= 0.5

    if probability < 0.3:
        risk_level = "Low"
    elif probability < 0.6:
        risk_level = "Moderate"
    else:
        risk_level = "High"

    return disease_present, risk_level


# ──────────────────────────────────────────────
# 6. RULE-BASED DISEASE CLASSIFICATION
# ──────────────────────────────────────────────

def infer_disease(data):
    """Use rule-based logic to classify the most likely heart condition."""

    if data["resting_ecg"] == 2:
        return "Possible Arrhythmia"

    if data["st_depression"] > 2 and data["exercise_induced_angina"] == 1:
        return "Myocardial Ischemia"

    if data["thalassemia"] in [6, 7]:
        return "Coronary Artery Disease"

    if data["chest_pain_type"] == 4:
        return "Asymptomatic Heart Disease"

    if (data["smoking_status"] == 1
            and data["diabetes"] == 1
            and data["serum_cholesterol"] > 240):
        return "High Cardiovascular Risk (Lifestyle-induced)"

    return "General Heart Disease Risk"


# ──────────────────────────────────────────────
# 7. EXPLANATION GENERATOR
# ──────────────────────────────────────────────

def generate_reasons(data):
    """Produce a list of human-readable contributing risk factors."""
    reasons = []

    if data["serum_cholesterol"] > 240:
        reasons.append(f"High cholesterol ({data['serum_cholesterol']} mg/dl, threshold: 240)")

    if data["resting_blood_pressure"] > 140:
        reasons.append(f"High blood pressure ({data['resting_blood_pressure']} mm Hg, threshold: 140)")

    if data["st_depression"] > 2:
        reasons.append(f"Significant ST depression ({data['st_depression']}, threshold: 2.0)")

    if data["exercise_induced_angina"] == 1:
        reasons.append("Exercise-induced angina detected")

    if data["smoking_status"] == 1:
        reasons.append("Active smoker (+5% risk adjustment)")

    if data["diabetes"] == 1:
        reasons.append("Diabetes present (+7% risk adjustment)")

    return reasons


# ──────────────────────────────────────────────
# 8. FINAL OUTPUT
# ──────────────────────────────────────────────

def display_results(probability, disease_present, risk_level, disease_name, reasons):
    """Print a clean, interpretable results summary to the console."""

    print("\n" + "=" * 55)
    print("               PREDICTION RESULTS")
    print("=" * 55)

    print(f"\n  Risk Score   : {probability * 100:.1f}%")
    print(f"  Risk Level   : {risk_level}")

    if disease_present:
        print(f"\n  ⚠  Heart disease indicators detected.")
        print(f"  Predicted Condition : {disease_name}")

        if reasons:
            print("\n  Contributing Factors:")
            for reason in reasons:
                print(f"    • {reason}")
        else:
            print("\n  No specific contributing factors identified beyond model prediction.")
    else:
        print("\n  ✓  No significant heart disease detected.")
        if reasons:
            print("\n  Note — the following factors were flagged for awareness:")
            for reason in reasons:
                print(f"    • {reason}")

    print("\n" + "=" * 55)
    print("  Disclaimer: This is a predictive tool, NOT a")
    print("  medical diagnosis. Consult a healthcare professional.")
    print("=" * 55 + "\n")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main():
    # 1. Load model
    model = load_model("heart_model.pkl")

    # 2. Collect input
    data = collect_user_input()

    # 3. Model prediction (raw probability)
    raw_probability = predict_risk(model, data)

    # 4. Lifestyle adjustment
    adjusted_probability = adjust_for_lifestyle(raw_probability, data)

    # 5. Binary decision + risk level
    disease_present, risk_level = classify_risk(adjusted_probability)

    # 6. Rule-based disease classification
    disease_name = infer_disease(data) if disease_present else None

    # 7. Explanation
    reasons = generate_reasons(data)

    # 8. Output
    display_results(adjusted_probability, disease_present, risk_level, disease_name, reasons)


if __name__ == "__main__":
    main()


# ──────────────────────────────────────────────
# NOTES:
# ──────────────────────────────────────────────
# • The .pkl model file (heart_model.pkl) MUST be placed in the
#   same directory as this script before running.
#
# • The filename in joblib.load() must EXACTLY match the actual
#   .pkl file name. If your file is named differently (e.g.
#   "my_heart_model.pkl"), update the argument in load_model().
#
# • Required packages: joblib, numpy
#   Install via:  pip install joblib numpy
# ──────────────────────────────────────────────
