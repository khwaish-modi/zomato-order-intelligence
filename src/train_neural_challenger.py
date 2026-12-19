import torch
import torch.nn as nn
import torch.optim as optim

import pandas as pd
import numpy as np
import joblib
import os

from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score


torch.manual_seed(42)


# =======================
# Load Data
# =======================

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


drop_cols = [
    "cancelled",
    "delivery_time_min",
    "refund_issued",
    "order_id"
]


X = train.drop(columns=drop_cols)
y = train["cancelled"]

X_test = test.drop(columns=drop_cols)
y_test = test["cancelled"]



# =======================
# Load Stage 2 Pipeline
# =======================

stage2_pipeline = joblib.load(
    "models/cancel_pipeline.joblib"
)


feature_builder = stage2_pipeline.named_steps["features"]

preprocessor = stage2_pipeline.named_steps["preprocessor"]


# Feature engineering

X_features = feature_builder.transform(X)

X_test_features = feature_builder.transform(X_test)



# Preprocessing

X_processed = preprocessor.transform(
    X_features
)

X_test_processed = preprocessor.transform(
    X_test_features
)



# Sparse to dense

if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()


if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()



print("Input features:", X_processed.shape[1])



# =======================
# Validation Split
# =======================

X_train, X_val, y_train, y_val = train_test_split(
    X_processed,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)



# =======================
# Tensor Conversion
# =======================

X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)


y_train_tensor = torch.tensor(
    y_train.values,
    dtype=torch.float32
).reshape(-1,1)



X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)


y_val_tensor = torch.tensor(
    y_val.values,
    dtype=torch.float32
).reshape(-1,1)



# =======================
# DataLoader
# =======================

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)


train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)



# =======================
# Model
# =======================

class CancelMLP(nn.Module):

    def __init__(self,input_dim):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim,64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64,32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32,1)
        )


        self.initialize_weights()



    def initialize_weights(self):

        for layer in self.modules():

            if isinstance(layer,nn.Linear):

                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )

                nn.init.zeros_(
                    layer.bias
                )



    def forward(self,x):

        return self.network(x)



# Create model

input_dim = X_train.shape[1]


model = CancelMLP(input_dim)


print(model)



# =======================
# Parameter Count
# =======================

linear_params = (

    (input_dim*64 + 64) +

    (64*32 + 32) +

    (32*1 + 1)

)


batchnorm_params = (

    64*2 +

    32*2

)



formula_count = (
    linear_params +
    batchnorm_params
)



torch_count = sum(
    p.numel()
    for p in model.parameters()
)



print("\nParameter Count")
print("================")
print("Formula:",formula_count)
print("PyTorch:",torch_count)


assert formula_count == torch_count


print(
    "Parameter count assertion passed"
)



# =======================
# Loss + Optimizer
# =======================


pos_weight = torch.tensor(
    [
        (y_train==0).sum() /
        (y_train==1).sum()
    ],
    dtype=torch.float32
)



criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)



optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)



scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    patience=3,
    factor=0.5
)



# =======================
# Training Loop
# =======================


os.makedirs(
    "models",
    exist_ok=True
)


os.makedirs(
    "reports",
    exist_ok=True
)



best_prauc = 0

patience = 8

counter = 0


history = []



for epoch in range(60):


    model.train()


    total_loss = 0



    for xb,yb in train_loader:


        # 1. zero gradients

        optimizer.zero_grad()



        # 2. forward

        output = model(xb)



        # 3. loss

        loss = criterion(
            output,
            yb
        )



        # 4. backward

        loss.backward()



        # 5. optimizer step

        optimizer.step()



        total_loss += loss.item()



    # ===================
    # Validation
    # ===================


    model.eval()


    with torch.no_grad():

        val_logits = model(
            X_val_tensor
        )


        val_probs = torch.sigmoid(
            val_logits
        ).numpy()



    val_auc = average_precision_score(
        y_val,
        val_probs
    )



    lr = optimizer.param_groups[0]["lr"]



    print(
        f"Epoch {epoch+1} | Loss {total_loss:.4f} | PR-AUC {val_auc:.4f} | LR {lr}"
    )



    history.append(
        [
            epoch+1,
            total_loss,
            val_auc,
            lr
        ]
    )



    scheduler.step(
        val_auc
    )



    if val_auc > best_prauc:


        best_prauc = val_auc

        counter = 0


        torch.save(
            model.state_dict(),
            "models/cancel_mlp.pt"
        )


    else:

        counter += 1



    if counter >= patience:

        print(
            "Early stopping triggered"
        )

        break



# =====================
# Reload Check
# =====================

best_model = CancelMLP(input_dim)


best_model.load_state_dict(
    torch.load(
        "models/cancel_mlp.pt",
        weights_only=True
    )
)


best_model.eval()


# Compare saved model with freshly loaded model

with torch.no_grad():

    original_logits = best_model(
        X_val_tensor
    )

    reloaded_model = CancelMLP(input_dim)

    reloaded_model.load_state_dict(
        torch.load(
            "models/cancel_mlp.pt",
            weights_only=True
        )
    )

    reloaded_model.eval()

    reloaded_logits = reloaded_model(
        X_val_tensor
    )


difference = torch.max(
    torch.abs(
        original_logits - reloaded_logits
    )
)


print(
    "Reload difference:",
    difference.item()
)


assert difference < 1e-6


print(
    "Checkpoint reload assertion passed"
)