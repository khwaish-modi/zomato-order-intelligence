import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# -----------------------
# Load data
# -----------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


# -----------------------
# Remove leakage columns
# -----------------------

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
# Column types
# -----------------------

num_cols = X_train.select_dtypes(
    include=np.number
).columns


cat_cols = X_train.select_dtypes(
    exclude=np.number
).columns



# -----------------------
# Preprocessing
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
# Unpruned Tree
# -----------------------

full_tree = Pipeline(
    [
        (
            "prep",
            preprocessor
        ),

        (
            "model",
            DecisionTreeClassifier(
                criterion="gini",
                random_state=42
            )
        )
    ]
)


full_tree.fit(
    X_train,
    y_train
)


train_prob = full_tree.predict_proba(
    X_train
)[:,1]


test_prob = full_tree.predict_proba(
    X_test
)[:,1]


print("\n====================")
print("Unpruned Decision Tree")
print("====================")


print(
    "Train PR-AUC:",
    average_precision_score(
        y_train,
        train_prob
    )
)


print(
    "Test PR-AUC:",
    average_precision_score(
        y_test,
        test_prob
    )
)



# -----------------------
# Pruned Tree
# -----------------------

pruned_tree = Pipeline(
    [
        (
            "prep",
            preprocessor
        ),

        (
            "model",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=4,
                min_samples_leaf=20,
                random_state=42
            )
        )
    ]
)



pruned_tree.fit(
    X_train,
    y_train
)


train_prob = pruned_tree.predict_proba(
    X_train
)[:,1]


test_prob = pruned_tree.predict_proba(
    X_test
)[:,1]



print("\n====================")
print("Pruned Decision Tree")
print("====================")


train_auc = average_precision_score(
    y_train,
    train_prob
)

test_auc = average_precision_score(
    y_test,
    test_prob
)


print(
    "Train PR-AUC:",
    train_auc
)


print(
    "Test PR-AUC:",
    test_auc
)


print(
    "Gap:",
    train_auc-test_auc
)



# -----------------------
# Root Gini Verification
# -----------------------

tree_model = pruned_tree.named_steps["model"]


root_counts = np.bincount(
    y_train
)


prob = root_counts / root_counts.sum()


manual_gini = 1 - np.sum(prob**2)


library_gini = tree_model.tree_.impurity[0]


print("\n====================")
print("Root Gini")
print("====================")


print(
    "Manual:",
    manual_gini
)

print(
    "Library:",
    library_gini
)


assert abs(
    manual_gini-library_gini
) < 1e-9


print(
    "Gini Assertion Passed"
)



# -----------------------
# Print Rules
# -----------------------

print("\n====================")
print("Tree Rules")
print("====================")


print(
    export_text(
        tree_model,
        max_depth=4
    )
)