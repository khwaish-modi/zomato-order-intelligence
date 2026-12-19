import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load cleaned data

orders = pd.read_csv("data/orders_cleaned.csv")


# Separate features and target

X = orders.drop("delivery_time_min", axis=1)
y = orders["delivery_time_min"]


# Remove ID and timestamp columns

X = X.drop(
    ["order_id", "customer_id", "restaurant_id", "order_ts"],
    axis=1
)


# Feature groups

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "promo_used"
]


numerical_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]


# Preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# Train test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Create model pipeline

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        )
    ]
)


# Train model

print("Training model...")

model.fit(
    X_train,
    y_train
)


# Prediction

predictions = model.predict(X_test)


# Evaluation

mae = mean_absolute_error(
    y_test,
    predictions
)


rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)


r2 = r2_score(
    y_test,
    predictions
)


print("\nModel Performance")
print("-----------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Save model

joblib.dump(
    model,
    "models/eta_model.pkl"
)


print("\nETA model saved!")