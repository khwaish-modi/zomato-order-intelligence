# Cancellation Risk Prediction Model Report

## Objective

Predict whether an order will be cancelled.

## Problem Type

Binary Classification

## Dataset

Total orders: 12000

Class Distribution:

- Completed orders: 11216
- Cancelled orders: 784

## Model Used

Random Forest Classifier

Class balancing:
class_weight = balanced

## Features Used

Numerical:
- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- delivery_time_min

Categorical:
- city
- weather
- payment_mode
- promo_used

## Performance

Accuracy:
92.46%

Precision:
36.36%

Recall:
20.38%

F1 Score:
26.12%

ROC-AUC:
72.88%

## Model Output

Saved model:

models/cancellation_model.pkl

## Conclusion

The model provides a baseline cancellation risk prediction system.
Further improvement can be achieved through advanced sampling techniques and model tuning.