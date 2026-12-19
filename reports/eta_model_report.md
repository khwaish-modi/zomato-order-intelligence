# ETA Prediction Model Report

## Objective

Predict delivery time (`delivery_time_min`) for Zomato orders.

## Model Used

Random Forest Regressor

## Dataset

- Training samples: 9600
- Testing samples: 2400

## Features Used

Numerical:
- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load

Categorical:
- city
- weather
- payment_mode
- promo_used

## Performance

MAE:
4.52 minutes

RMSE:
5.90 minutes

R2 Score:
0.84

## Model Output

Saved model:

models/eta_model.pkl