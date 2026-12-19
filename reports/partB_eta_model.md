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

## Linear Regression and KNN Models

### Linear Regression

A Linear Regression model was trained using the ETA preprocessing pipeline.

Test RMSE:

**5.1913 minutes**

Compared with the baseline RMSE of 14.7496 minutes, the linear model reduces RMSE by approximately 64.8%.

### KNN Regression

A KNN Regressor was evaluated using 5-fold cross-validation.

| k | Mean CV RMSE |
|---|---|
|3|7.6580|
|5|7.2337|
|7|7.0873|
|9|6.9921|
|11|6.9355|
|13|6.9199|
|15|6.9082|
|17|6.9065|
|19|6.9082|
|21|6.9209|
|23|6.9269|
|25|6.9419|
|27|6.9555|
|29|6.9704|
|31|6.9898|

The best value was:

**k = 17**

with a cross-validation RMSE of:

**6.9065 minutes**

### Linear Regression Coefficients

The three largest coefficients by absolute value were:

| Feature | Coefficient | Interpretation |
|---|---:|---|
|weather_heavy_rain|14.03|Heavy rain increases predicted delivery time compared with the baseline weather category|
|distance_km|11.10|Greater delivery distance increases ETA|
|hour_cos|7.30|Time-of-day patterns affect delivery duration|

One-hot encoded coefficients represent differences from the baseline category.

## Regularisation Models

Ridge, Lasso and ElasticNet models were evaluated using 5-fold cross-validation.

| Model | Best Parameters | CV RMSE |
|---|---|---|
| Ridge | Selected using alpha grid | 5.0511 |
| Lasso | alpha = 0.005179 | 5.0499 |
| ElasticNet | alpha = 0.0007197, l1_ratio = 0.8 | 5.0509 |

The alpha values were selected using a logarithmic search grid.

### Lasso Feature Selection

Lasso reduced some coefficients exactly to zero.

Number of zero coefficients:

**3**

| Feature | Interpretation |
|---|---|
| cat__city_Mumbai | No additional contribution compared with baseline city |
| cat__price_tier_3 | No additional contribution compared with baseline price tier |
| cat__distance_band_medium | No additional contribution compared with baseline distance category |

Lasso can perform feature selection because the L1 penalty can force coefficients to exactly zero. Ridge uses L2 regularisation and shrinks coefficients without removing features completely.

## Tree Ensemble Models

### Random Forest Regressor

A Random Forest model was trained using the ETA validation split:

- Training/validation split: 80/20
- Random state: 42
- Out-of-bag scoring enabled

| Metric | Score |
|---|---:|
| OOB R² | 0.8590 |
| Validation R² | 0.8574 |
| Test R² | 0.8545 |

### Random Forest Feature Importance

#### Impurity-based Importance

| Feature | Importance |
|---|---:|
| distance_km | 0.6826 |
| prep_time_min | 0.1520 |
| distance_rain_interaction | 0.0709 |
| rider_load | 0.0256 |
| weather_heavy_rain | 0.0146 |

#### Permutation Importance

| Feature | Importance |
|---|---:|
| distance_km | 1.1419 |
| prep_time_min | 0.2323 |
| weather | 0.1505 |
| rider_load | 0.0403 |
| order_ts | 0.0311 |

Impurity and permutation importance may differ because impurity importance measures how frequently features are used for splitting, while permutation importance measures the impact on prediction performance when feature information is shuffled.

### XGBoost Regressor

An XGBoost model was trained using the same ETA validation split with early stopping.

| Metric | Value |
|---|---:|
| Test RMSE | 5.0684 |
| Best iteration | 135 |

Early stopping selected the optimal number of boosting iterations based only on the validation set.