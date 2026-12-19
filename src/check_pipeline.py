import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression

from eta_pipeline import create_eta_pipeline


train = pd.read_csv("data/train.csv")


freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


X = train.drop(
    columns=[
        "delivery_time_min",
        "order_id",
        "cancelled",
        "refund_issued"
    ]
)

y = train["delivery_time_min"]


pipeline = create_eta_pipeline(
    freq_counts,
    drop_first=True
)


# Fit preprocessing only
pipeline.fit(X, y)


X_transformed = pipeline.transform(X)


if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()


rank_matrix = np.column_stack(
    [
        np.ones(len(X_transformed)),
        X_transformed
    ]
)


rank = np.linalg.matrix_rank(rank_matrix)


print("Transformed shape:", X_transformed.shape)

print(
    "Matrix rank:",
    rank
)

print(
    "Expected rank:",
    X_transformed.shape[1] + 1
)


assert rank == X_transformed.shape[1] + 1

print("Rank check passed!")