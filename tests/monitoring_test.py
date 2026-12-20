import sys
from pathlib import Path
import random
import pandas as pd

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from app.main import app


client = TestClient(app)


def create_payload(row):

    return {
        "restaurant_id": int(row["restaurant_id"]),
        "customer_id": int(row["customer_id"]),
        "order_ts": row["order_ts"],
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "prep_time_min": float(row["prep_time_min"]),
        "rider_load": float(row["rider_load"]),
        "promo_used": int(row["promo_used"]),
        "weather": row["weather"]
        if pd.notna(row["weather"])
        else "clear",
        "city": row["city"],
        "payment_mode": row["payment_mode"]
    }


with TestClient(app) as client:

    df = pd.read_csv(
        BASE_DIR / "data" / "test.csv"
    )


    rows = (
        df
        .dropna()
        .sample(
            200,
            random_state=42
        )
    )


    for _, row in rows.iterrows():

        payload = create_payload(row)


        # ETA request
        r1 = client.post(
            "/predict/eta",
            json=payload
        )

        assert r1.status_code == 200


        # Cancel request
        r2 = client.post(
            "/predict/cancel-risk",
            json=payload
        )

        assert r2.status_code == 200


print("200 monitoring requests completed")


# Fetch metrics

with TestClient(app) as client:

    response = client.get(
        "/metrics"
    )

    print(response.json())