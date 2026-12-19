import pandas as pd
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score
)


# -----------------------
# Load data
# -----------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


# Target
y_train = train["cancelled"]
y_test = test["cancelled"]


# -----------------------
# Class distribution
# -----------------------

print("Training class counts:")
print(y_train.value_counts())

print("\nTest class counts:")
print(y_test.value_counts())


print("\nTraining cancellation rate:")
print(y_train.mean())

print("\nTest cancellation rate:")
print(y_test.mean())


# -----------------------
# Dummy classifier
# -----------------------

dummy = DummyClassifier(
    strategy="most_frequent"
)

dummy.fit(
    np.zeros((len(y_train),1)),
    y_train
)


dummy_pred = dummy.predict(
    np.zeros((len(y_test),1))
)


dummy_accuracy = accuracy_score(
    y_test,
    dummy_pred
)


print("\nDummy Accuracy:")
print(dummy_accuracy)


# -----------------------
# No skill PR-AUC
# -----------------------

no_skill_prob = np.repeat(
    y_train.mean(),
    len(y_test)
)


pr_auc = average_precision_score(
    y_test,
    no_skill_prob
)


print("\nNo Skill PR-AUC:")
print(pr_auc)