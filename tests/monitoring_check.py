import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from app.main import app

from fastapi.testclient import TestClient
from app.main import app
from mlops.monitoring import metrics
import time

payload = {
    "restaurant_id": 10,
    "order_ts": "2026-12-20 19:30:00",
    "items": 2,
    "order_value_inr": 450,
    "distance_km": 5.2,
    "prep_time_min": 20,
    "rider_load": 3,
    "promo_used": 0,
    "weather": "clear",
    "city": "Hyderabad",
    "payment_mode": "UPI",
    "customer_id": 101
}


with TestClient(app) as client:

    for i in range(100):
        start = time.time()

        r = client.post(
            "/predict/eta",
            json=payload
        )

        latency = (time.time()-start)*1000

    for i in range(100):
        start = time.time()

        r = client.post(
            "/predict/cancel-risk",
            json=payload
        )

        latency = (time.time()-start)*1000

    print(metrics.report())