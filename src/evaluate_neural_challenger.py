import torch
import joblib
import json
import pandas as pd
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)


# Load data

test = pd.read_csv("data/test.csv")


drop_cols = [
    "cancelled",
    "delivery_time_min",
    "refund_issued",
    "order_id"
]


X_test = test.drop(columns=drop_cols)
y_test = test["cancelled"]



# Load Stage 2 pipeline

pipeline = joblib.load(
    "models/cancel_pipeline.joblib"
)


X_features = pipeline.named_steps["features"].transform(
    X_test
)


X_processed = pipeline.named_steps["preprocessor"].transform(
    X_features
)


if hasattr(X_processed,"toarray"):
    X_processed = X_processed.toarray()



# ----------------------
# Stage 2 model
# ----------------------

stage2_model = pipeline.named_steps["model"]


stage2_prob = stage2_model.predict_proba(
    X_processed
)[:,1]


with open(
    "models/cancel_threshold.json"
) as f:
    threshold_data=json.load(f)


threshold = threshold_data["threshold"]


stage2_pred = (
    stage2_prob >= threshold
)



# ----------------------
# Neural Network
# ----------------------

class CancelMLP(torch.nn.Module):

    def __init__(self,input_dim):

        super().__init__()

        self.network=torch.nn.Sequential(

            torch.nn.Linear(input_dim,64),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU(),

            torch.nn.Linear(64,32),
            torch.nn.BatchNorm1d(32),
            torch.nn.ReLU(),

            torch.nn.Linear(32,1)
        )


    def forward(self,x):
        return self.network(x)



model = CancelMLP(
    X_processed.shape[1]
)


model.load_state_dict(
    torch.load(
        "models/cancel_mlp.pt",
        weights_only=True
    )
)


model.eval()


with torch.no_grad():

    logits=model(
        torch.tensor(
            X_processed,
            dtype=torch.float32
        )
    )


nn_prob=torch.sigmoid(
    logits
).numpy().ravel()



nn_pred = nn_prob >= threshold



# ----------------------
# Evaluation
# ----------------------

def evaluate(name,prob,pred):

    tn,fp,fn,tp = confusion_matrix(
        y_test,
        pred
    ).ravel()


    cost = (
        120*fn +
        15*fp
    ) / len(y_test) * 1000


    print("\n",name)

    print("PR-AUC:",
          average_precision_score(y_test,prob))

    print("Precision:",
          precision_score(y_test,pred))

    print("Recall:",
          recall_score(y_test,pred))

    print("Cost:",
          cost)

    print(
        confusion_matrix(
            y_test,
            pred
        )
    )



evaluate(
    "Stage 2 Logistic",
    stage2_prob,
    stage2_pred
)


evaluate(
    "Neural Network",
    nn_prob,
    nn_pred
)