import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

from eta_pipeline import create_eta_pipeline


# Load data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


# Frequency encoding counts from training only
freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)


# Remove leakage columns
drop_cols = [
    "delivery_time_min",
    "order_id",
    "cancelled",
    "refund_issued"
]


X_train = train.drop(columns=drop_cols)
y_train = train["delivery_time_min"]

X_test = test.drop(columns=drop_cols)
y_test = test["delivery_time_min"]


# Cross validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# -------------------------
# Linear Regression
# -------------------------

linear_pipeline = Pipeline([
    (
        "features",
        create_eta_pipeline(freq_counts).named_steps["features"]
    ),
    (
        "preprocessor",
        create_eta_pipeline(freq_counts).named_steps["preprocessor"]
    ),
    (
        "model",
        LinearRegression()
    )
])


linear_pipeline.fit(
    X_train,
    y_train
)


linear_pred = linear_pipeline.predict(X_test)


linear_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        linear_pred
    )
)


print("\nLinear Regression RMSE:")
print(linear_rmse)


# -------------------------
# KNN Regression
# -------------------------

knn_results = []


for k in range(3, 32, 2):

    knn_pipeline = Pipeline([
        (
            "features",
            create_eta_pipeline(freq_counts).named_steps["features"]
        ),
        (
            "preprocessor",
            create_eta_pipeline(freq_counts).named_steps["preprocessor"]
        ),
        (
            "model",
            KNeighborsRegressor(
                n_neighbors=k
            )
        )
    ])


    scores = cross_val_score(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )


    rmse = -scores.mean()


    knn_results.append(
        {
            "k": k,
            "cv_rmse": rmse
        }
    )


results = pd.DataFrame(knn_results)

print("\nKNN CV Results")
print(results)


results.to_csv(
    "reports/knn_cv_results.csv",
    index=False
)


best_k = (
    results
    .sort_values("cv_rmse")
    .iloc[0]["k"]
)


print("\nBest k:", best_k)


# -------------------------
# Linear coefficients
# -------------------------

preprocessor = linear_pipeline.named_steps["preprocessor"]

feature_names = (
    preprocessor
    .get_feature_names_out()
)


coefficients = pd.DataFrame(
    {
        "feature": feature_names,
        "coefficient": linear_pipeline.named_steps["model"].coef_
    }
)


coefficients["abs"] = (
    coefficients["coefficient"]
    .abs()
)


print("\nTop coefficients")
print(
    coefficients
    .sort_values(
        "abs",
        ascending=False
    )
    .head(3)
)


coefficients.to_csv(
    "reports/linear_coefficients.csv",
    index=False
)