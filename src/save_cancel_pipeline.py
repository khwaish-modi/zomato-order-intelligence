import pandas as pd
import numpy as np
import joblib
import os
import hashlib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from features import build_features


# -----------------------
# Load data
# -----------------------

train = pd.read_csv(
    "data/train.csv"
)


# -----------------------
# Leakage removal
# -----------------------

drop_cols = [
    "cancelled",
    "delivery_time_min",
    "refund_issued",
    "order_id"
]


X_train = train.drop(
    columns=drop_cols
)

y_train = train["cancelled"]


# -----------------------
# Training frequency counts
# -----------------------

freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


# -----------------------
# Apply feature building once
# to identify columns
# -----------------------

feature_builder = FunctionTransformer(
    build_features,
    kw_args={
        "freq_counts": freq_counts
    }
)


temp = feature_builder.transform(
    X_train.copy()
)


num_cols = temp.select_dtypes(
    include=np.number
).columns

cat_cols = temp.select_dtypes(
    exclude=np.number
).columns


# -----------------------
# Preprocessor
# -----------------------

preprocessor = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        )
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
                        SimpleImputer(
                            strategy="most_frequent"
                        )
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
# Final pipeline
# -----------------------

pipeline = Pipeline(
    [
        (
            "features",
            feature_builder
        ),

        (
            "preprocessor",
            preprocessor
        ),

        (
            "model",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
)


# -----------------------
# Train
# -----------------------

pipeline.fit(
    X_train,
    y_train
)


# -----------------------
# Save
# -----------------------

os.makedirs(
    "models",
    exist_ok=True
)


path = "models/cancel_pipeline.joblib"


joblib.dump(
    pipeline,
    path,
    compress=3
)


# -----------------------
# Hash + size
# -----------------------

size_mb = (
    os.path.getsize(path)
    /
    (1024*1024)
)


sha = hashlib.sha256()

with open(path,"rb") as f:
    for chunk in iter(
        lambda:f.read(4096),
        b""
    ):
        sha.update(chunk)


print("Saved:", path)
print("Size MB:", size_mb)
print("SHA256:", sha.hexdigest())