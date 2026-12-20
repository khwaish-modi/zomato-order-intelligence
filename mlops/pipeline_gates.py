import sys
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    mean_squared_error,
    average_precision_score
)

sys.path.append("src")


TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"

ETA_MODEL = "models/eta_pipeline.joblib"
CANCEL_MODEL = "models/cancel_pipeline.joblib"

EXPECTED_FEATURE_COUNT = 31


# -------------------------
# Data Quality Gate
# -------------------------

def data_quality_gate():

    print("\n--- Data Quality Gate ---")

    passed = True
    reasons = []

    df = pd.read_csv(TRAIN_PATH)

    try:

        eta_model = joblib.load(
            ETA_MODEL
        )

        X = df.drop(
            columns=[
                "delivery_time_min",
                "cancelled"
            ],
            errors="ignore"
        )


        transformed = (
            eta_model
            .named_steps["features"]
            .transform(X)
        )


        transformed = (
            eta_model
            .named_steps["preprocessor"]
            .transform(transformed)
        )


        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()


        if np.isnan(transformed).any():

            reasons.append(
                "Missing values remain after imputation"
            )


        if transformed.shape[1] != EXPECTED_FEATURE_COUNT:

            reasons.append(
                f"Feature count mismatch: {transformed.shape[1]} instead of {EXPECTED_FEATURE_COUNT}"
            )


    except Exception as e:

        reasons.append(
            f"Feature validation failed: {e}"
        )


    if "cancelled" not in df.columns:

        reasons.append(
            "Cancelled target missing"
        )

    else:

        if not set(
            df["cancelled"].unique()
        ).issubset({0,1}):

            reasons.append(
                "Cancelled target is not binary"
            )


        minority_share = min(
            df["cancelled"].mean(),
            1-df["cancelled"].mean()
        )


        if minority_share < 0.05:

            reasons.append(
                f"Minority class below 5% ({minority_share:.2%})"
            )


    constants = [
        c for c in df.columns
        if df[c].nunique(dropna=False)<=1
    ]


    if constants:

        reasons.append(
            f"Constant features found: {constants}"
        )


    if reasons:
        passed = False


    print(
        "PASS" if passed else "FAIL"
    )


    for r in reasons:
        print("-", r)


    return passed



# -------------------------
# Model Gate
# -------------------------

def model_gate():

    print("\n--- Model Gate ---")

    passed = True
    reasons = []


    eta_model = joblib.load(
        ETA_MODEL
    )

    cancel_model = joblib.load(
        CANCEL_MODEL
    )


    test = pd.read_csv(
        TEST_PATH
    )


    X = test.drop(
        columns=[
            "delivery_time_min",
            "cancelled"
        ],
        errors="ignore"
    )


    # ETA RMSE

    eta_pred = eta_model.predict(X)

    rmse = np.sqrt(
    mean_squared_error(
        test["delivery_time_min"],
        eta_pred
    )
)


    baseline = np.sqrt(
        np.mean(
            (
                test["delivery_time_min"]
                -
                test["delivery_time_min"].mean()
            )**2
        )
    )


    improvement = (
        1 - rmse / baseline
    )


    if improvement < 0.30:

        reasons.append(
            f"ETA RMSE improvement only {improvement:.2%}"
        )


    # Cancel PR AUC

    probs = cancel_model.predict_proba(X)[:,1]


    if np.isnan(probs).any():

        reasons.append(
            "Cancel probabilities contain NaN"
        )


    pr_auc = average_precision_score(
        test["cancelled"],
        probs
    )


    positive_rate = (
        test["cancelled"].mean()
    )


    if pr_auc < 2 * positive_rate:

        reasons.append(
            f"PR-AUC {pr_auc:.3f} below required {2*positive_rate:.3f}"
        )


    if reasons:
        passed = False


    print(
        "PASS" if passed else "FAIL"
    )


    for r in reasons:
        print("-", r)


    return passed



# -------------------------
# Output Gate
# -------------------------

def output_gate():

    print("\n--- Output Gate ---")

    passed = True
    reasons = []


    eta_model = joblib.load(
        ETA_MODEL
    )

    cancel_model = joblib.load(
        CANCEL_MODEL
    )


    test = pd.read_csv(
        TEST_PATH
    )


    X = test.drop(
        columns=[
            "delivery_time_min",
            "cancelled"
        ],
        errors="ignore"
    )


    eta_predictions = (
        eta_model.predict(X)
    )


    if np.any(
        eta_predictions <= 0
    ):

        reasons.append(
            "ETA predictions contain non-positive values"
        )


    cancel_predictions = (
        cancel_model.predict(X)
    )


    if not set(
        np.unique(cancel_predictions)
    ).issubset({0,1}):

        reasons.append(
            "Cancel labels are not binary"
        )


    if reasons:
        passed = False


    print(
        "PASS" if passed else "FAIL"
    )


    for r in reasons:
        print("-", r)


    return passed



if __name__ == "__main__":


    results = [

        data_quality_gate(),

        model_gate(),

        output_gate()

    ]


    if all(results):

        print("\nAll gates passed")
        sys.exit(0)


    else:

        print("\nPipeline blocked")
        sys.exit(1)