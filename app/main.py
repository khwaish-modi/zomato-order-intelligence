import pandas as pd
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))

import joblib
import json
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0"
)

MODEL_DIR = BASE_DIR / "models"

eta_model = joblib.load(MODEL_DIR / "eta_pipeline.joblib")
cancel_model = joblib.load(MODEL_DIR / "cancel_pipeline.joblib")

with open(MODEL_DIR / "cancel_threshold.json") as f:
    cancel_threshold = json.load(f)["threshold"]

MODEL_VERSION = "1.0"


# -------------------
# Basic endpoints
# -------------------

@app.get("/")
def home():
    return {
        "message": "Zomato Order Intelligence API running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


@app.get("/info")
def info():
    return {
        "models": {
            "eta": "eta_pipeline.joblib",
            "cancel": "cancel_pipeline.joblib"
        },
        "version": MODEL_VERSION,
        "features": []
    }


# -------------------
# Request validation
# -------------------

class OrderRequest(BaseModel):
    restaurant_id: int
    customer_id: int
    order_ts: str

    items: int = Field(..., ge=1)
    order_value_inr: float
    distance_km: float
    prep_time_min: float
    rider_load: float
    promo_used: int

    weather: str
    city: str
    payment_mode: str
# -------------------
# Prediction APIs
# -------------------

@app.post("/predict/eta")
def predict_eta(order: OrderRequest):

    input_df = pd.DataFrame([order.model_dump()])

    prediction = eta_model.predict(
        input_df
    )[0]

    return {
        "eta_minutes": float(prediction),
        "model_version": MODEL_VERSION
    }


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderRequest):

    input_df = pd.DataFrame([order.model_dump()])

    # Feature required by cancel model
    input_df["is_value_outlier"] = (
        input_df["order_value_inr"] > 1000
    ).astype(int)

    probability = float(
        cancel_model.predict_proba(input_df)[0][1]
    )

    threshold = cancel_threshold

    return {
        "cancel_probability": probability,
        "flag": probability >= threshold,
        "threshold": threshold,
        "model_version": MODEL_VERSION
    }
# -------------------
# Support endpoint
# -------------------

class SupportRequest(BaseModel):
    question: str


@app.post("/support/ask")
def support(request: SupportRequest):

    return {
        "answer": "Support assistant placeholder",
        "refused": False,
        "sources": [],
        "guardrail_decisions": {}
    }