"""
Flask REST API for the Truck Delay Prediction model.
"""

import os
import json
import logging
import traceback
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

# ── App setup ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "dev-secret")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH   = os.path.join(BASE_DIR, "outputs", "model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "outputs", "feature_cols.json")
LOG_PATH     = os.path.join(BASE_DIR, "logs", "predictions.csv")

model        = None
feature_cols = None
model_loaded_at = None

# ── Load model ─────────────────────────────────────────────
def load_model():
    global model, feature_cols, model_loaded_at

    if not os.path.exists(MODEL_PATH):
        logger.error("Model not found. Run pipeline first.")
        return False

    model = joblib.load(MODEL_PATH)
    feature_cols = json.load(open(FEATURE_PATH))
    model_loaded_at = datetime.utcnow().isoformat()

    logger.info(f"Model loaded: {type(model).__name__}")
    return True

load_model()

# ── Health Check ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "ok",
        "message": "🚚 Truck Delay Prediction API is running",
        "model": type(model).__name__ if model else "not loaded",
        "features": len(feature_cols) if feature_cols else 0
    })

# ── Input Processing ─────────────────────────────────────────────
def build_input_df(payload):
    df = pd.DataFrame([payload])

    # Feature engineering
    if "scheduled_time" in df.columns:
        df["scheduled_time"] = pd.to_datetime(df["scheduled_time"], errors="coerce")
        df["hour"] = df["scheduled_time"].dt.hour
        df["day_of_week"] = df["scheduled_time"].dt.dayofweek
        df.drop(columns=["scheduled_time"], inplace=True)

    # One-hot encode
    df = pd.get_dummies(df)

    # Align columns
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_cols]

    return df

# ── Predict ─────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()

    if not data:
        return jsonify({"error": "Invalid JSON"}), 400

    try:
        df = build_input_df(data)

        prob = float(model.predict_proba(df)[0][1])
        pred = int(prob >= 0.5)

        return jsonify({
            "prediction": pred,
            "label": "Delayed" if pred else "On Time",
            "probability": round(prob, 4),
            "confidence": f"{max(prob,1-prob):.1%}",
            "risk_level": (
                "High" if prob > 0.7 else
                "Medium" if prob > 0.4 else
                "Low"
            )
        })

    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

# ── Run Server ─────────────────────────────────────────────
if __name__ == "__main__":
    port = 5000
    app.run(host="0.0.0.0", port=port)