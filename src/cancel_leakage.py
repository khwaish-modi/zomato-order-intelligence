import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score


# Load data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


# Target
y_train = train["cancelled"]
y_test = test["cancelled"]


# -----------------------------
# Leakage model (WRONG)
# -----------------------------

leak_features = [
    "delivery_time_min",
    "refund_issued"
]

X_train_leak = train[leak_features]
X_test_leak = test[leak_features]


leak_model = LogisticRegression(
    max_iter=1000
)


leak_model.fit(
    X_train_leak,
    y_train
)


leak_prob = leak_model.predict_proba(
    X_test_leak
)[:,1]


leak_auc = roc_auc_score(
    y_test,
    leak_prob
)


print(
    "Leakage Model ROC-AUC:",
    round(leak_auc, 6)
)



# -----------------------------
# Correct exclusions
# -----------------------------

print("\nExcluded leakage columns:")
print("""
delivery_time_min:
- Target variable
- Not available when ETA/cancellation risk is predicted

refund_issued:
- Created after cancellation handling
- Not available at order time
""")



# -----------------------------
# Clean feature list
# -----------------------------

excluded = [
    "cancelled",
    "delivery_time_min",
    "refund_issued",
    "order_id"
]


features = [
    col for col in train.columns
    if col not in excluded
]


print("\nLeak-free feature count:")
print(len(features))

print("\nFeatures used:")
print(features)