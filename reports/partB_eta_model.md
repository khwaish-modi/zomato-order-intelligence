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

## Feature Engineering and Leakage Register

### Feature Engineering

The ETA pipeline uses a single preprocessing path where feature generation is performed using:

`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`

The restaurant frequency counts are calculated once from the training set using:

`train["restaurant_id"].value_counts().to_dict()`

These counts do not use the target variable and are therefore safe to compute from the training data.

Created features:

- hour extracted from order timestamp
- peak hour flag (19:00–21:00)
- cyclical hour encoding using sine and cosine transformation
- restaurant frequency encoding
- distance × rain interaction feature
- distance band feature


### Leakage Register

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Identifier only and has no predictive meaning |
| delivery_time_min | Excluded | Target variable; using it would leak the answer |
| cancelled | Excluded | Cancellation outcome is known after prediction |
| refund_issued | Excluded | Generated after order outcome |
| prep_time_min | Included | Available operationally when ETA is estimated |
| rider_load | Included | Rider workload information is available during prediction |


### Linear Model Rank Verification

After preprocessing:

- Transformed feature matrix shape: (9568, 31)
- Matrix including intercept shape: 32 columns
- Computed matrix rank: 32

The design matrix has full column rank.