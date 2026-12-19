import pandas as pd
import numpy as np
import shap

from xgboost import XGBClassifier

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


# -----------------------
# Load data
# -----------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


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
# XGBoost
# -----------------------

model = XGBClassifier(
    eval_metric="logloss",
    scale_pos_weight=(
        (y_train==0).sum()
        /
        (y_train==1).sum()
    ),
    random_state=42
)


pipe = Pipeline(
    [
        ("prep", preprocessor),
        ("model", model)
    ]
)


pipe.fit(
    X_train,
    y_train
)


# Transform data for SHAP

X_train_transformed = (
    pipe.named_steps["prep"]
    .transform(X_train)
)

X_test_transformed = (
    pipe.named_steps["prep"]
    .transform(X_test)
)


# Feature names

feature_names = (
    pipe.named_steps["prep"]
    .get_feature_names_out()
)


# -----------------------
# SHAP
# -----------------------

explainer = shap.TreeExplainer(
    pipe.named_steps["model"]
)


shap_values = explainer(
    X_test_transformed
)


values = shap_values.values


# -----------------------
# Global importance
# -----------------------

importance = pd.DataFrame(
    {
        "feature":feature_names,
        "mean_abs_shap":
        np.abs(values).mean(axis=0)
    }
)


importance = importance.sort_values(
    "mean_abs_shap",
    ascending=False
)


print("\nTop 5 SHAP Features")
print(
    importance.head(5)
)


# -----------------------
# Three orders
# -----------------------

prob = pipe.predict_proba(
    X_test
)[:,1]


indices = [
    np.argmax(prob),
    np.argsort(prob)[len(prob)//2],
    np.argmin(prob)
]


raw_output = pipe.named_steps["model"].predict(
    X_test_transformed,
    output_margin=True
)


print("\nOrder Explanations")


for idx in indices:

    base = explainer.expected_value

    shap_sum = (
        base +
        values[idx].sum()
    )


    print("\nOrder:",idx)

    print(
        "Probability:",
        prob[idx]
    )

    print(
        "Base value:",
        base
    )

    print(
        "Raw output:",
        raw_output[idx]
    )

    print(
        "SHAP sum:",
        shap_sum
    )


    assert np.isclose(
        shap_sum,
        raw_output[idx],
        atol=1e-4
    )


    contrib = pd.DataFrame(
        {
            "feature":feature_names,
            "value":values[idx]
        }
    )

    contrib["abs"] = (
        contrib["value"]
        .abs()
    )


    print(
        contrib.sort_values(
            "abs",
            ascending=False
        ).head(3)
    )


print("\nSHAP Additivity Assertion Passed")