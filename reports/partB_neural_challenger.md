# Part B – Stage 3: Neural Network Challenger

## Task 17 – Neural Network Architecture

A Multi-Layer Perceptron (MLP) was implemented in PyTorch by subclassing `nn.Module`.

Architecture:

Input (9051 features)
→ Linear(9051, 64)
→ BatchNorm1d(64)
→ ReLU
→ Linear(64, 32)
→ BatchNorm1d(32)
→ ReLU
→ Linear(32, 1)

The output layer does not use Batch Normalisation or ReLU.

All linear layers were initialized using He (Kaiming) initialization and all biases were initialized to zero.

### Parameter Count

Formula calculation

Linear layers

- (9051 × 64 + 64) = 579,328
- (64 × 32 + 32) = 2,080
- (32 × 1 + 1) = 33

Total Linear Parameters = 581,441

Batch Normalisation

- BatchNorm(64) = 64 γ + 64 β = 128
- BatchNorm(32) = 32 γ + 32 β = 64

Total BatchNorm Parameters = 192

Total Parameters (Formula)

581,441 + 192 = **581,633**

PyTorch count

```
581633
```

Assertion passed.

---

## Task 18 – Loss Function and Optimizer

The model uses:

- BCEWithLogitsLoss
- Positive class weighting using `pos_weight`
- Adam optimizer
- Initial learning rate = 0.001

---

## Task 19 – Training Procedure

The Stage 2 preprocessing pipeline was reused and converted to dense arrays before training.

Training configuration:

- Validation split = 20%
- Stratified split
- Random seed = 42
- Batch size = 256
- DataLoader with shuffle enabled

Each training batch followed the required five steps:

1. Zero gradients
2. Forward pass
3. Compute loss
4. Backward pass
5. Optimizer step

Validation evaluation was performed with gradient tracking disabled using:

```python
with torch.no_grad():
```

---

## Task 20 – Learning Rate Scheduler and Early Stopping

A ReduceLROnPlateau scheduler monitored validation PR-AUC.

Configuration:

- patience = 3
- factor = 0.5

Early stopping monitored validation PR-AUC with:

- patience = 8
- maximum epochs = 60

Training stopped after Epoch 10.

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

The best model weights were saved as:

```
models/cancel_mlp.pt
```

The saved weights were reloaded into a freshly constructed model.

Maximum logit difference after reload:

```
0.0
```

Checkpoint reload assertion passed.

---

## Task 21 – Comparison with Stage 2 Model

The neural network was evaluated using the same Stage 2 threshold rule.

| Model | PR-AUC | Precision | Recall | Cost (INR/1000 orders) |
|------|------:|------:|------:|------:|
|Stage 2 Logistic Regression|0.3410|0.2582|0.5541|5079.43|
|Neural Network|0.2717|0.0683|1.0000|13432.27|

### Confusion Matrix

#### Stage 2 Logistic Regression

```
[[1985 250]
 [70 87]]
```

#### Neural Network

```
[[93 2142]
 [0 157]]
```

---

## Recommendation

Although the neural network achieved perfect recall, it generated a very large number of false positives, resulting in substantially lower precision and a much higher operational cost. The Stage 2 Logistic Regression model achieved a higher PR-AUC (0.3410 vs 0.2717), much better precision, and reduced the business cost from INR 13,432 to INR 5,079 per 1,000 orders. In addition, Logistic Regression is easier to interpret, simpler to deploy, and already has threshold tuning and SHAP-based analysis available from Stage 2. Therefore, the Logistic Regression model is recommended for production deployment.