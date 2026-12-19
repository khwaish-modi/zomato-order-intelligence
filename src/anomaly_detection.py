import pandas as pd
import numpy as np
import os

from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score


os.makedirs("reports", exist_ok=True)


# ==========================
# Load Data
# ==========================

orders = pd.read_csv(
    "data/orders_cleaned.csv"
)

truth = pd.read_csv(
    "data/anomaly_truth.csv"
)


print(orders.head())
print(truth.head())


# Convert truth orders to set

true_anomalies = set(
    truth["order_id"]
)



# ==========================
# Helper Function
# ==========================

def evaluate(flags):

    predicted = set(
        orders.loc[flags, "order_id"]
    )


    y_true = orders["order_id"].isin(
        true_anomalies
    )

    y_pred = orders["order_id"].isin(
        predicted
    )


    tp = ((y_true == 1) & (y_pred == 1)).sum()


    return {
        "Flagged_Count": len(predicted),
        "TP": tp,
        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "F1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        )
    }



# ==========================
# Method 1: Z Score
# ==========================

value = orders["order_value_inr"]

z_score = (
    (value - value.mean())
    /
    value.std()
)


z_flags = abs(z_score) > 3


z_result = evaluate(z_flags)



# ==========================
# Method 2: IQR
# ==========================

Q1 = value.quantile(0.25)
Q3 = value.quantile(0.75)

IQR = Q3-Q1


iqr_flags = (
    (value < Q1 - 1.5*IQR)
    |
    (value > Q3 + 1.5*IQR)
)


iqr_result = evaluate(iqr_flags)



# ==========================
# Method 3: Isolation Forest
# ==========================


iso_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]


X = orders[iso_features]


imputer = SimpleImputer(
    strategy="median"
)


X = imputer.fit_transform(X)



iso = IsolationForest(
    contamination=0.01,
    random_state=42
)


prediction = iso.fit_predict(X)


iso_flags = prediction == -1


iso_result = evaluate(
    iso_flags
)



# ==========================
# Results Table
# ==========================

results = pd.DataFrame(
    [
        ["Z-score", *z_result.values()],
        ["IQR", *iqr_result.values()],
        ["Isolation Forest", *iso_result.values()]
    ],
    columns=[
        "Method",
        "Flagged_Count",
        "TP",
        "Precision",
        "Recall",
        "F1"
    ]
)


print(results)


results.to_csv(
    "reports/anomaly_results.csv",
    index=False
)



# ==========================
# Sensitivity Analysis
# ==========================

sensitivity=[]


for c in [0.005,0.01,0.02]:

    iso = IsolationForest(
        contamination=c,
        random_state=42
    )


    pred = iso.fit_predict(X)

    flags = pred == -1


    result=evaluate(flags)


    sensitivity.append(
        [
            c,
            result["Flagged_Count"],
            result["TP"],
            result["Precision"],
            result["Recall"],
            result["F1"]
        ]
    )


sensitivity_df=pd.DataFrame(
    sensitivity,
    columns=[
        "Contamination",
        "Flagged_Count",
        "TP",
        "Precision",
        "Recall",
        "F1"
    ]
)


print("\nSensitivity")
print(sensitivity_df)


sensitivity_df.to_csv(
    "reports/isolation_sensitivity.csv",
    index=False
)


print("Anomaly detection completed")