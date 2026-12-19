import pandas as pd
import numpy as np
import hashlib
import json
import os

from sklearn.model_selection import (
    KFold,
    cross_validate,
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from eta_pipeline import create_eta_pipeline


# -----------------------
# Load data
# -----------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


drop_cols = [
    "delivery_time_min",
    "order_id",
    "cancelled",
    "refund_issued"
]


X = train.drop(columns=drop_cols)
y = train["delivery_time_min"]

X_test = test.drop(columns=drop_cols)
y_test = test["delivery_time_min"]


freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


# Fixed ETA validation split
X_train_eta, X_val_eta, y_train_eta, y_val_eta = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------
# SHA256
# -----------------------

sha = hashlib.sha256()

with open("data/train.csv", "rb") as f:
    sha.update(f.read())

data_version = sha.hexdigest()


print("Data hash:")
print(data_version)


# -----------------------
# Cross Validation
# -----------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


runs = []


# -----------------------
# Experiment function
# -----------------------

def add_run(
    run_id,
    model_name,
    params,
    pipeline
):

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        return_train_score=False
    )


    # Validation RMSE
    pipeline.fit(
        X_train_eta,
        y_train_eta
    )

    val_pred = pipeline.predict(
        X_val_eta
    )

    val_rmse = np.sqrt(
        mean_squared_error(
            y_val_eta,
            val_pred
        )
    )


    runs.append(
        {
            "run_id": run_id,
            "model": model_name,
            "data_version": data_version,
            "params_json": json.dumps(params),
            "cv_rmse_mean": -scores["test_score"].mean(),
            "cv_rmse_std": scores["test_score"].std(),
            "val_rmse": val_rmse,
            "test_rmse": "",
            "test_mae": "",
            "test_r2": "",
            "notes": "Cross validation run"
        }
    )


# -----------------------
# Ridge experiments
# -----------------------

alphas = [
    0.001,
    0.01,
    0.1,
    1,
    10
]


count = 1


for alpha in alphas:

    model = Ridge(
        alpha=alpha
    )

    pipe = create_eta_pipeline(
        freq_counts
    )

    pipe.steps.append(
        (
            "model",
            model
        )
    )


    add_run(
        f"RIDGE_{count}",
        "Ridge",
        {
            "alpha": alpha
        },
        pipe
    )

    count += 1

# -----------------------
# Ridge Grid Search
# -----------------------

ridge_pipe = create_eta_pipeline(
    freq_counts
)

ridge_pipe.steps.append(
    (
        "model",
        Ridge()
    )
)


ridge_grid = {
    "model__alpha": [
        0.001,
        0.01,
        0.1,
        1,
        10,
        100
    ]
}


grid_search = GridSearchCV(
    ridge_pipe,
    ridge_grid,
    cv=cv,
    scoring="neg_root_mean_squared_error"
)


grid_search.fit(
    X,
    y
)


print("Best Ridge Grid Params:")
print(grid_search.best_params_)

# -----------------------
# Random Forest experiments
# -----------------------

for depth in [
    3,
    5,
    7,
    10,
    12,
    15,
    20
]:

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=depth,
        random_state=42
    )


    pipe = create_eta_pipeline(
        freq_counts
    )

    pipe.steps.append(
        (
            "model",
            model
        )
    )


    add_run(
        f"RF_{depth}",
        "RandomForest",
        {
            "max_depth": depth
        },
        pipe
    )

# -----------------------
# Random Forest Randomized Search
# -----------------------

rf_pipe = create_eta_pipeline(
    freq_counts
)


rf_pipe.steps.append(
    (
        "model",
        RandomForestRegressor(
            random_state=42
        )
    )
)


rf_params = {
    "model__n_estimators": [
        100,
        200,
        300,
        400
    ],
    "model__max_depth": [
        3,
        5,
        7,
        10,
        15,
        20
    ],
    "model__min_samples_leaf": [
        1,
        5,
        10,
        15
    ]
}


random_search = RandomizedSearchCV(
    rf_pipe,
    rf_params,
    n_iter=20,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    random_state=42
)


random_search.fit(
    X,
    y
)


print("Best RF Random Search Params:")
print(random_search.best_params_)
# -----------------------
# FINAL MODEL
# -----------------------

final_pipe = create_eta_pipeline(
    freq_counts
)

final_model = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=10,
    random_state=42
)


final_pipe.steps.append(
    (
        "model",
        final_model
    )
)


# validation RMSE for FINAL configuration

final_pipe.fit(
    X_train_eta,
    y_train_eta
)


final_val_pred = final_pipe.predict(
    X_val_eta
)


final_val_rmse = np.sqrt(
    mean_squared_error(
        y_val_eta,
        final_val_pred
    )
)


# refit on complete training data

final_pipe.fit(
    X,
    y
)


test_pred = final_pipe.predict(
    X_test
)


runs.append(
    {
        "run_id": "FINAL",
        "model": "RandomForest",
        "data_version": data_version,
        "params_json": json.dumps(
            {
                "n_estimators":200,
                "min_samples_leaf":10
            }
        ),
        "cv_rmse_mean": "",
        "cv_rmse_std": "",
        "val_rmse": final_val_rmse,
        "test_rmse": np.sqrt(
            mean_squared_error(
                y_test,
                test_pred
            )
        ),
        "test_mae": mean_absolute_error(
            y_test,
            test_pred
        ),
        "test_r2": r2_score(
            y_test,
            test_pred
        ),
        "notes": "Final selected model"
    }
)


# -----------------------
# Save log
# -----------------------

os.makedirs(
    "experiments",
    exist_ok=True
)


pd.DataFrame(runs).to_csv(
    "experiments/experiment_log.csv",
    index=False
)


print("Experiment log created")
print("Total runs:", len(runs))