import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)


# Load dataset

orders = pd.read_csv(
    "data/orders_cleaned.csv"
)


# Separate features and target

X = orders.drop(
    "cancelled",
    axis=1
)

y = orders["cancelled"]


# Remove unnecessary columns

X = X.drop(
    [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts"
    ],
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
    "rider_load",
    "delivery_time_min"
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
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


# Split data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Model

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced"
            )
        )
    ]
)


print("Training cancellation model...")


model.fit(
    X_train,
    y_train
)


# Predictions

predictions = model.predict(
    X_test
)

probabilities = model.predict_proba(
    X_test
)[:, 1]


# Evaluation

print("\nModel Performance")
print("-----------------")

print(
    "Accuracy:",
    accuracy_score(y_test, predictions)
)

print(
    "Precision:",
    precision_score(y_test, predictions)
)

print(
    "Recall:",
    recall_score(y_test, predictions)
)

print(
    "F1 Score:",
    f1_score(y_test, predictions)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_test, probabilities)
)


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)


# Save model

joblib.dump(
    model,
    "models/cancellation_model.pkl"
)


print("\nCancellation model saved!")