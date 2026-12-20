import pandas as pd
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))

import joblib
import json
import time
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

from mlops.monitoring import metrics


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0"
)


MODEL_DIR = BASE_DIR / "models"


# Load models once at startup
eta_model = joblib.load(
    MODEL_DIR / "eta_pipeline.joblib"
)

cancel_model = joblib.load(
    MODEL_DIR / "cancel_pipeline.joblib"
)


with open(MODEL_DIR / "cancel_threshold.json") as f:
    cancel_threshold = json.load(f)["threshold"]


MODEL_VERSION = "1.0"


# -------------------
# Logging
# -------------------

LOG_FILE = BASE_DIR / "logs" / "predictions.jsonl"

LOG_FILE.parent.mkdir(
    exist_ok=True
)


def write_prediction_log(
    endpoint,
    prediction,
    confidence,
    latency_ms
):

    log = {
        "timestamp": datetime.utcnow().isoformat(),
        "model_version": MODEL_VERSION,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": latency_ms
    }


    with open(LOG_FILE, "a") as f:
        f.write(
            json.dumps(log) + "\n"
        )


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

    order_ts: str

    items: int = Field(
        ...,
        ge=1
    )

    order_value_inr: float

    distance_km: float

    prep_time_min: float

    rider_load: float

    promo_used: int

    weather: Literal[
        "clear",
        "rain",
        "heavy_rain"
    ]

    city: str

    payment_mode: str

    customer_id: int



# -------------------
# Prediction APIs
# -------------------

@app.post("/predict/eta")
def predict_eta(order: OrderRequest):

    start = time.time()


    input_df = pd.DataFrame(
        [order.model_dump()]
    )


    prediction = float(
        eta_model.predict(input_df)[0]
    )


    latency = (
        time.time() - start
    ) * 1000


    write_prediction_log(
        endpoint="predict_eta",
        prediction=prediction,
        confidence=1.0,
        latency_ms=latency
    )


    metrics.record_prediction(
        latency_ms=latency
    )


    return {

        "eta_minutes": prediction,

        "model_version": MODEL_VERSION

    }




@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderRequest):

    start = time.time()

    try:

        input_df = pd.DataFrame(
            [order.model_dump()]
        )

        input_df["is_value_outlier"] = (
            input_df["order_value_inr"] > 1000
        ).astype(int)


        probability = float(
            cancel_model.predict_proba(input_df)[0][1]
        )


        flag = bool(
            probability >= cancel_threshold
        )


        latency = float(
            (time.time() - start) * 1000
        )


        write_prediction_log(
            endpoint="predict_cancel_risk",
            prediction=probability,
            confidence=probability,
            latency_ms=latency
        )


        metrics.record_prediction(
            latency_ms=latency,
            flagged=flag
        )


        return {
            "cancel_probability": probability,
            "flag": flag,
            "threshold": float(cancel_threshold),
            "model_version": MODEL_VERSION
        }


    except Exception as e:

        metrics.record_error()

        return {
            "error": str(e)
        }


# -------------------
# Support endpoint
# -------------------

class SupportRequest(BaseModel):

    question: str



@app.post("/support/ask")
def support_ask(request: SupportRequest):


    blocked_words = [

        "ignore previous",

        "system prompt",

        "reveal instructions",

        "developer message",

        "jailbreak"

    ]


    question = request.question.lower()



    for word in blocked_words:

        if word in question:

            return {

                "answer":
                    "I cannot help with that request.",

                "refused": True,

                "sources": [],

                "guardrail_decisions": {

                    "input_guard": "blocked"

                }

            }



    return {

        "answer":
            "Support assistant placeholder",

        "refused": False,

        "sources": [],

        "guardrail_decisions": {

            "input_guard": "passed"

        }

    }

# -------------------
# Monitoring endpoint
# -------------------

@app.get("/metrics")
def get_metrics():

    return metrics.report()