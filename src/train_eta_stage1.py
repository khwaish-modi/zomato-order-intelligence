import pandas as pd
from sklearn.metrics import mean_squared_error
import numpy as np


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


y_train = train["delivery_time_min"]
y_test = test["delivery_time_min"]


baseline_prediction = np.full(
    len(test),
    y_train.mean()
)


rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_prediction
    )
)


print("Baseline RMSE:", rmse)
print("Training mean:", y_train.mean())