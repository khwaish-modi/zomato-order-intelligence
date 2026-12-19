import pandas as pd
import joblib
import os
import hashlib

from sklearn.ensemble import RandomForestRegressor

from eta_pipeline import create_eta_pipeline


# Load training data

train = pd.read_csv(
    "data/train.csv"
)


drop_cols = [
    "delivery_time_min",
    "order_id",
    "cancelled",
    "refund_issued"
]


X_train = train.drop(
    columns=drop_cols
)

y_train = train[
    "delivery_time_min"
]


# Frequency encoding counts

freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


# Create pipeline

pipeline = create_eta_pipeline(
    freq_counts
)


model = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=10,
    random_state=42
)


pipeline.steps.append(
    (
        "model",
        model
    )
)


# Train final model

pipeline.fit(
    X_train,
    y_train
)


# Save

os.makedirs(
    "models",
    exist_ok=True
)


path = "models/eta_pipeline.joblib"


joblib.dump(
    pipeline,
    path,
    compress=3
)


# File size

size_mb = (
    os.path.getsize(path)
    /
    (1024*1024)
)


# SHA256

sha = hashlib.sha256()

with open(
    path,
    "rb"
) as f:
    sha.update(f.read())


print("Saved:", path)
print("Size MB:", size_mb)
print("SHA256:", sha.hexdigest())