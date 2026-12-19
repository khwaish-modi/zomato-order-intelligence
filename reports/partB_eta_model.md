# Part B — ETA Regression Model

## Problem Framing

### Business Problem

The objective is to provide customers with a reliable estimated delivery time before placing an order.

### Machine Learning Problem

- Target variable: `delivery_time_min`
- Problem type: Supervised Regression
- Input: Order, restaurant, distance, weather and operational features
- Output: Predicted delivery time in minutes

### Success Metric

The primary evaluation metric is:

**RMSE (Root Mean Squared Error)**

RMSE measures the average prediction error in minutes. Lower RMSE indicates more accurate delivery time estimates.

### Baseline Model

The baseline predicts the training-set mean delivery time for every order.

The baseline is evaluated on the test set only as a reporting metric.

Success criterion:

The final model should reduce test RMSE by at least 30% compared with the baseline RMSE.

### Baseline Result

Training mean delivery time: 53.9166 minutes

Baseline Test RMSE: 14.7496 minutes

The baseline predicts the training-set mean delivery time for every test order.

The final model must achieve at least 30% reduction in RMSE compared with this baseline.

Target RMSE:

14.7496 × 0.70 = 10.3247 minutes

Therefore, the final ETA model should achieve a test RMSE below approximately 10.32 minutes.