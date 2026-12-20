import sys
from pathlib import Path

sys.path.append("src")

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix, precision_score


BASE_DIR = Path(__file__).resolve().parent.parent


TEST_PATH = BASE_DIR / "data" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = BASE_DIR / "models" / "cancel_threshold.json"


def calculate_fairness():

    print("\n--- Fairness Evaluation ---")

    # Load data
    df = pd.read_csv(TEST_PATH)

    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH) as f:
        import json
        threshold = json.load(f)["threshold"]


    # Features
    X = df.drop(
        columns=["cancelled"],
        errors="ignore"
    )


    y_true = df["cancelled"]


    # Predictions
    probabilities = model.predict_proba(X)[:, 1]

    y_pred = (
        probabilities >= threshold
    ).astype(int)



    results = []


    for city in df["city"].unique():

        mask = df["city"] == city

        y_city = y_true[mask]
        pred_city = y_pred[mask]


        tn, fp, fn, tp = confusion_matrix(
            y_city,
            pred_city,
            labels=[0,1]
        ).ravel()


        selection_rate = pred_city.mean()


        tpr = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0
        )


        fpr = (
            fp / (fp + tn)
            if (fp + tn) > 0
            else 0
        )


        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0
        )


        results.append({

            "city": city,

            "selection_rate":
                round(selection_rate,4),

            "TPR":
                round(tpr,4),

            "FPR":
                round(fpr,4),

            "Precision":
                round(precision,4),

            "samples":
                len(y_city),

            "positives":
                int(y_city.sum())

        })


    fairness_df = pd.DataFrame(results)


    print("\nCity-wise Fairness Metrics\n")
    print(fairness_df.to_string(index=False))


    # -----------------------
    # Fairness measures
    # -----------------------


    max_selection = (
        fairness_df["selection_rate"].max()
    )

    min_selection = (
        fairness_df["selection_rate"].min()
    )


    demographic_parity_difference = (
        max_selection - min_selection
    )


    max_tpr = fairness_df["TPR"].max()

    min_tpr = fairness_df["TPR"].min()


    equal_opportunity_difference = (
        max_tpr - min_tpr
    )


    selection_ratio = (
        min_selection / max_selection
        if max_selection > 0
        else 0
    )


    print("\nFairness Summary")

    print(
        "Demographic Parity Difference:",
        round(
            demographic_parity_difference,
            4
        )
    )


    print(
        "Equal Opportunity Difference:",
        round(
            equal_opportunity_difference,
            4
        )
    )


    print(
        "Selection Ratio:",
        round(
            selection_ratio,
            4
        )
    )


    if selection_ratio < 0.80:

        print(
            "⚠ Selection ratio below 0.80: flagged"
        )

    else:

        print(
            "Selection ratio acceptable"
        )



if __name__ == "__main__":

    calculate_fairness()