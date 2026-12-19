import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score

from xgboost import XGBRegressor

from eta_pipeline import create_eta_pipeline


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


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


# ETA validation split
X_train_eta, X_val_eta, y_train_eta, y_val_eta = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ======================
# Random Forest
# ======================

rf_pipeline = create_eta_pipeline(freq_counts)

rf_model = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=10,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)


rf_pipeline.steps.append(
    ("model", rf_model)
)


rf_pipeline.fit(
    X_train_eta,
    y_train_eta
)


val_pred = rf_pipeline.predict(X_val_eta)

test_pred = rf_pipeline.predict(X_test)


print("\nRandom Forest")

print(
    "OOB R2:",
    rf_pipeline.named_steps["model"].oob_score_
)

print(
    "Validation R2:",
    r2_score(y_val_eta, val_pred)
)

print(
    "Test R2:",
    r2_score(y_test, test_pred)
)


# ======================
# RF Feature Importance
# ======================

preprocessor = (
    rf_pipeline
    .named_steps["preprocessor"]
)


feature_names = (
    preprocessor
    .get_feature_names_out()
)


importance = pd.DataFrame(
    {
        "feature": feature_names,
        "importance":
        rf_pipeline.named_steps["model"].feature_importances_
    }
)


print("\nRF Impurity Importance")
print(
    importance
    .sort_values(
        "importance",
        ascending=False
    )
    .head(5)
)


importance.to_csv(
    "reports/rf_feature_importance.csv",
    index=False
)


# ======================
# Permutation Importance
# ======================

perm = permutation_importance(
    rf_pipeline,
    X_val_eta,
    y_val_eta,
    n_repeats=5,
    random_state=42,
    scoring="r2"
)


perm_df = pd.DataFrame(
    {
        "feature": X_val_eta.columns,
        "importance":
        perm.importances_mean
    }
)


print("\nPermutation Importance")
print(
    perm_df
    .sort_values(
        "importance",
        ascending=False
    )
    .head(5)
)


perm_df.to_csv(
    "reports/rf_permutation_importance.csv",
    index=False
)


# ======================
# XGBoost
# ======================

xgb_pipeline = create_eta_pipeline(freq_counts)

xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    early_stopping_rounds=20
)

xgb_pipeline.steps.append(
    ("model", xgb_model)
)


# Fit preprocessing separately for early stopping

feature_step = xgb_pipeline.named_steps["features"]
preprocessor = xgb_pipeline.named_steps["preprocessor"]


X_train_features = feature_step.transform(X_train_eta)
X_val_features = feature_step.transform(X_val_eta)


X_train_processed = preprocessor.fit_transform(
    X_train_features
)

X_val_processed = preprocessor.transform(
    X_val_features
)


xgb_pipeline.named_steps["model"].fit(
    X_train_processed,
    y_train_eta,
    eval_set=[
        (
            X_val_processed,
            y_val_eta
        )
    ],
    verbose=False
)
xgb_pred = xgb_pipeline.predict(X_test)

xgb_pred = xgb_pipeline.predict(X_test)


print("\nXGBoost")

print(
    "Test RMSE:",
    np.sqrt(
        mean_squared_error(
            y_test,
            xgb_pred
        )
    )
)

print(
    "Best iteration:",
    xgb_pipeline.named_steps["model"].best_iteration
)