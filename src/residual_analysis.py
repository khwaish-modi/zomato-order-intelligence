import pandas as pd
import numpy as np

from sklearn.metrics import mean_squared_error

import joblib


# -----------------------
# Load data
# -----------------------

test = pd.read_csv(
    "data/test.csv"
)

X_test = test.drop(
    columns=[
        "delivery_time_min",
        "order_id",
        "cancelled",
        "refund_issued"
    ]
)

y_test = test["delivery_time_min"]


# -----------------------
# Load final model
# -----------------------

model = joblib.load(
    "models/eta_pipeline.joblib"
)


# Predictions

pred = model.predict(
    X_test
)


test["prediction"] = pred

test["residual"] = (
    test["delivery_time_min"]
    -
    test["prediction"]
)


# -----------------------
# Overall residual stats
# -----------------------

print("Residual Mean:",
      test["residual"].mean())

print("Residual Std:",
      test["residual"].std())


print(
    "Overall RMSE:",
    np.sqrt(
        mean_squared_error(
            y_test,
            pred
        )
    )
)


# -----------------------
# RMSE by city
# -----------------------

city_rmse = (
    test.groupby("city")
    .apply(
        lambda x:
        np.sqrt(
            mean_squared_error(
                x["delivery_time_min"],
                x["prediction"]
            )
        )
    )
    .reset_index(
        name="rmse"
    )
)


print("\nCity RMSE")
print(city_rmse)


# -----------------------
# Distance bands
# -----------------------

def distance_band(x):

    if pd.isna(x):
        return "distance missing"

    elif x < 3:
        return "short"

    elif x < 8:
        return "medium"

    else:
        return "long"


test["distance_band"] = (
    test["distance_km"]
    .apply(distance_band)
)


distance_rmse = (
    test.groupby("distance_band")
    .apply(
        lambda x:
        pd.Series(
            {
                "rmse":
                np.sqrt(
                    mean_squared_error(
                        x["delivery_time_min"],
                        x["prediction"]
                    )
                ),
                "residual_std":
                x["residual"].std(),
                "count":
                len(x)
            }
        )
    )
    .reset_index()
)


print("\nDistance RMSE")
print(distance_rmse)


# -----------------------
# Save report
# -----------------------

distance_rmse.to_csv(
    "reports/distance_band_rmse.csv",
    index=False
)


city_rmse.to_csv(
    "reports/city_rmse.csv",
    index=False
)


print(
    "\nResidual analysis completed"
)