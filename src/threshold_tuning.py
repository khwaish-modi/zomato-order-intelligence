import pandas as pd
import numpy as np
import json
import os

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer


# -----------------------
# Load data
# -----------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


# -----------------------
# Remove leakage columns
# -----------------------

drop_cols = [
    "cancelled",
    "delivery_time_min",
    "refund_issued",
    "order_id"
]


X_train = train.drop(columns=drop_cols)
y_train = train["cancelled"]

X_test = test.drop(columns=drop_cols)
y_test = test["cancelled"]


# -----------------------
# Preprocessing
# -----------------------

num_cols = X_train.select_dtypes(
    include=np.number
).columns

cat_cols = X_train.select_dtypes(
    exclude=np.number
).columns


preprocessor = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]
            ),
            num_cols
        ),

        (
            "cat",
            Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            drop="first",
                            handle_unknown="ignore"
                        )
                    )
                ]
            ),
            cat_cols
        )
    ]
)


# -----------------------
# Logistic Regression
# -----------------------

model = LogisticRegression(
    max_iter=1000
)


pipe = Pipeline(
    [
        ("prep", preprocessor),
        ("model", model)
    ]
)


# -----------------------
# Out-of-fold predictions
# -----------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


oof_prob = cross_val_predict(
    pipe,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba"
)[:, 1]


# -----------------------
# Cost calculation
# -----------------------

def calculate_cost(y_true, prob, threshold):

    pred = (
        prob >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred
    ).ravel()

    cost = (
        120 * fn +
        15 * fp
    )

    return (
        cost / len(y_true)
    ) * 1000



# -----------------------
# Threshold sweep
# -----------------------

threshold_results = []


for threshold in np.arange(
    0.05,
    0.96,
    0.01
):

    cost = calculate_cost(
        y_train,
        oof_prob,
        threshold
    )

    threshold_results.append(
        {
            "threshold": round(threshold,2),
            "cost": cost
        }
    )


results = pd.DataFrame(
    threshold_results
)


best = results.loc[
    results["cost"].idxmin()
]


print("\nBest Threshold:")
print(best)



# -----------------------
# Train final model
# -----------------------

pipe.fit(
    X_train,
    y_train
)


test_prob = pipe.predict_proba(
    X_test
)[:,1]


best_threshold = float(
    best["threshold"]
)


test_pred = (
    test_prob >= best_threshold
).astype(int)



print("\nTest Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        test_pred
    )
)


print(
    "Precision:",
    precision_score(
        y_test,
        test_pred
    )
)


print(
    "Recall:",
    recall_score(
        y_test,
        test_pred
    )
)


print(
    "Cost per 1000 orders:",
    calculate_cost(
        y_test,
        test_prob,
        best_threshold
    )
)



# -----------------------
# Save threshold
# -----------------------

os.makedirs(
    "models",
    exist_ok=True
)


with open(
    "models/cancel_threshold.json",
    "w"
) as f:

    json.dump(
        {
            "threshold": best_threshold
        },
        f,
        indent=4
    )


print(
    "\nSaved: models/cancel_threshold.json"
)