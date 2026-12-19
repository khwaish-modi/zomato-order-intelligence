import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# -----------------------
# Load data
# -----------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


# -----------------------
# Remove leakage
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
# Preprocessing
# -----------------------

num_cols = X_train.select_dtypes(
    include=np.number
).columns

cat_cols = X_train.select_dtypes(
    exclude=np.number
).columns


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
# Function
# -----------------------

def evaluate(name, model):

    pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("model", model)
        ]
    )

    pipe.fit(
        X_train,
        y_train
    )

    pred = pipe.predict(
        X_test
    )

    prob = pipe.predict_proba(
        X_test
    )[:,1]


    cm = confusion_matrix(
        y_test,
        pred
    )


    print("\n===================")
    print(name)
    print("===================")

    print("Confusion Matrix:")
    print(cm)

    print(
        "Precision:",
        precision_score(
            y_test,
            pred
        )
    )

    print(
        "Recall:",
        recall_score(
            y_test,
            pred
        )
    )

    print(
        "F1:",
        f1_score(
            y_test,
            pred
        )
    )


    return pipe, pred, prob



# -----------------------
# Default Logistic
# -----------------------

model1 = LogisticRegression(
    max_iter=1000
)

pipe1, pred1, prob1 = evaluate(
    "Default Logistic Regression",
    model1
)



# -----------------------
# Class Weighted Logistic
# -----------------------

model2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)


pipe2, pred2, prob2 = evaluate(
    "Balanced Logistic Regression",
    model2
)



# -----------------------
# Probability vs Prediction
# -----------------------

print("\nFive predictions comparison")

comparison = pd.DataFrame(
    {
        "Actual": y_test.iloc[:5].values,
        "Probability": prob1[:5],
        "Prediction": pred1[:5]
    }
)

print(comparison)



# -----------------------
# Manual metric verification
# -----------------------

cm = confusion_matrix(
    y_test,
    pred1
)

print("\nConfusion Matrix Used:")
print(cm)


tn, fp, fn, tp = cm.ravel()


precision_manual = tp / (tp + fp)

recall_manual = tp / (tp + fn)

f1_manual = (
    2 * precision_manual * recall_manual /
    (precision_manual + recall_manual)
)


print("\nManual Verification")

print("Precision:",
      precision_manual)

print("Recall:",
      recall_manual)

print("F1:",
      f1_manual)


print("\nLibrary Verification")

print("Precision:",
      precision_score(y_test,pred1))

print("Recall:",
      recall_score(y_test,pred1))

print("F1:",
      f1_score(y_test,pred1))