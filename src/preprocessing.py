import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


# Load cleaned dataset
orders = pd.read_csv("data/orders_cleaned.csv")


# Target variable
X = orders.drop("delivery_time_min", axis=1)
y = orders["delivery_time_min"]


# Remove columns not useful for prediction
X = X.drop(
    ["order_id", "customer_id", "restaurant_id", "order_ts"],
    axis=1
)


# Identify column types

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


# Preprocessing pipeline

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


# Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# Save preprocessing objects

joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

print("Preprocessor saved!")