import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Load dataset

orders = pd.read_csv(
    "data/orders_cleaned.csv"
)


# Load cancellation model

model = joblib.load(
    "models/cancellation_model.pkl"
)


# Prepare data

X = orders.drop(
    "cancelled",
    axis=1
)

y = orders["cancelled"]


X = X.drop(
    [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts"
    ],
    axis=1
)


# Predictions

predictions = model.predict(X)


# Confusion matrix

cm = confusion_matrix(
    y,
    predictions
)


print("Confusion Matrix:")
print(cm)


# Feature importance

rf_model = model.named_steps["model"]


feature_importance = pd.DataFrame(
    {
        "importance": rf_model.feature_importances_
    }
)


feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False
)


print("\nTop Features:")
print(feature_importance.head(10))


# Save feature importance

feature_importance.to_csv(
    "reports/feature_importance.csv",
    index=False
)


print("\nAnalysis completed!")