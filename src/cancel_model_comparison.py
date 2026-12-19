import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


# -----------------------
# Load data
# -----------------------

train = pd.read_csv("data/train.csv")

drop_cols = [
    "cancelled",
    "delivery_time_min",
    "refund_issued",
    "order_id"
]

X = train.drop(columns=drop_cols)
y = train["cancelled"]


# -----------------------
# Preprocessing
# -----------------------

num_cols = X.select_dtypes(
    include=np.number
).columns

cat_cols = X.select_dtypes(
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
# Models
# -----------------------

models = {

"Logistic Regression":
LogisticRegression(
    max_iter=1000
),


"Balanced Logistic":
LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
),


"SMOTE Logistic":
ImbPipeline(
    [
        (
            "prep",
            preprocessor
        ),
        (
            "smote",
            SMOTE(
                random_state=42
            )
        ),
        (
            "model",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
),


"Random Forest":
RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
),


"XGBoost":

XGBClassifier(
    n_estimators=200,
    scale_pos_weight=
        (y==0).sum()/(y==1).sum(),
    eval_metric="logloss",
    random_state=42
)

}



# -----------------------
# CV setup
# -----------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


scoring = {
    "precision":
        make_scorer(
            precision_score,
            zero_division=0
        ),

    "recall":
        make_scorer(
            recall_score,
            zero_division=0
        ),

    "f1":
        make_scorer(
            f1_score,
            zero_division=0
        ),

    "pr_auc":
        "average_precision",

    "roc_auc":
        "roc_auc"
}



results = []


# -----------------------
# Run comparison
# -----------------------

for name, model in models.items():

    print("\nRunning:", name)


    if isinstance(
        model,
        ImbPipeline
    ):
        pipe = model

    else:
        pipe = Pipeline(
            [
                (
                    "prep",
                    preprocessor
                ),
                (
                    "model",
                    model
                )
            ]
        )


    scores = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False
    )


    results.append(
        {
            "Model":name,

            "Precision":
            scores["test_precision"].mean(),

            "Recall":
            scores["test_recall"].mean(),

            "F1":
            scores["test_f1"].mean(),

            "PR_AUC":
            scores["test_pr_auc"].mean(),

            "PR_AUC_STD":
            scores["test_pr_auc"].std(),

            "ROC_AUC":
            scores["test_roc_auc"].mean()
        }
    )


df = pd.DataFrame(results)

print("\n======================")
print("Model Comparison")
print("======================")

print(df)


df.to_csv(
    "reports/cancel_model_comparison.csv",
    index=False
)

print("\nSaved comparison report")