# Stage 3 – Neural Network Challenger

## Task 17 – Model Architecture

Neural Network:

Input → Linear(9051 → 64)
→ BatchNorm
→ ReLU
→ Linear(64 → 32)
→ BatchNorm
→ ReLU
→ Linear(32 → 1)

Weights were initialized using He (Kaiming) initialization.

### Parameter Count

Formula count:

581633

PyTorch count:

581633

Assertion passed.


---

## Task 18 – Loss Function

Loss:
BCEWithLogitsLoss

Positive class weight:
Computed from the training data.

Optimizer:
Adam


---

## Task 19 – Training

Validation split:

20% (stratified, random_state=42)

Batch size:

256

Training loop per batch:

1. Zero gradients
2. Forward pass
3. Compute loss
4. Backpropagation
5. Optimizer step

Validation evaluation was performed with gradient tracking disabled using torch.no_grad().


---

## Task 20 – Scheduler and Early Stopping

Learning-rate scheduler:

ReduceLROnPlateau

Early stopping:

Patience = 8

Maximum epochs = 60

### Training History

| Epoch | Loss | Validation PR-AUC | Learning Rate |
|------:|------:|------:|------:|
|1|36.0844|0.2037|0.0010|
|2|25.5751|0.2635|0.0010|
|3|18.7473|0.2117|0.0010|
|4|11.0438|0.1994|0.0010|
|5|5.4188|0.1979|0.0010|
|6|2.8456|0.1847|0.0010|
|7|1.8307|0.1878|0.0005|
|8|1.4628|0.1771|0.0005|
|9|1.2333|0.1754|0.0005|
|10|1.0433|0.1784|0.0005|

Early stopping triggered after Epoch 10.

The best model weights were saved to:

models/cancel_mlp.pt

The saved weights were reloaded into a freshly constructed model.

Reload assertion:

Maximum logit difference = 0.0

Checkpoint reload assertion passed.


---

## Task 21 – Comparison with Stage 2 Model

Stage 2 threshold:

0.12

| Model | PR-AUC | Precision | Recall | Cost (INR / 1000 orders) |
|------|------:|------:|------:|------:|
| Stage 2 Logistic Regression | 0.3410 | 0.2582 | 0.5541 | 5079.43 |
| Neural Network | 0.2717 | 0.0683 | 1.0000 | 13432.27 |

### Recommendation

The Stage 2 Logistic Regression model should be deployed. It achieves a higher precision-recall AUC (0.3410 vs 0.2717), substantially higher precision, and a much lower operating cost (INR 5079.43 vs INR 13432.27 per 1000 orders). Although the neural network detects all cancelled orders, it produces a very large number of false positives, making it expensive to operate. Logistic regression is also simpler to interpret, easier to maintain, and already supports business threshold tuning, making it the preferred production model.