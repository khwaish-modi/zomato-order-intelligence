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
### Final Model Performance

The selected final model was a Random Forest Regressor.

Final Test RMSE:

**5.5639 minutes**

Compared with the baseline RMSE of 14.7496 minutes:

RMSE reduction:

((14.7496 - 5.5639) / 14.7496) × 100

= approximately **62.3%**

The final model successfully exceeds the required 30% RMSE reduction target.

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

For linear-family models, one-hot encoding was performed using `OneHotEncoder(drop="first", handle_unknown="ignore")` to avoid dummy variable multicollinearity. Unknown categories are ignored during transformation.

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

---

# Residual and Segment Analysis

The final ETA model was evaluated on the test set to understand prediction errors across different segments.

Residuals are calculated as:

**Residual = Actual delivery time - Predicted delivery time**

## Overall Residual Statistics

| Metric | Value |
|---|---:|
| Residual Mean |  0.005826134928360803 |
| Residual Standard Deviation | 5.565098143470115 |
| Test RMSE | 5.563937799186659 |

A residual mean close to zero indicates that the model does not have significant systematic overestimation or underestimation bias.

---

## RMSE by City

| City | RMSE |
|---|---:|
| Bengaluru | 5.473 |
| Delhi | 5.093 |
| Hyderabad | 5.669 |
| Mumbai | 5.375 |
| Pune | 6.169 |

The model performs consistently across cities, with the lowest error observed in Delhi and the highest error observed in Pune. This suggests that some city-specific operational factors may influence delivery time variations.

---

## RMSE by Distance Segment

Distance bands used:

- Short: distance < 3 km
- Medium: 3 km ≤ distance < 8 km
- Long: distance ≥ 8 km

Orders with missing distance values were excluded from distance bands and reported separately.

| Distance Band | RMSE | Residual Std | Number of Orders |
|---|---:|---:|---:|
| Short | 4.396 | 4.399 | 943 |
| Medium | 4.869 | 4.863 | 1137 |
| Long | 7.403 | 7.306 | 221 |
| Distance Missing | 13.568 | 13.620 | 91 |

The error increases as delivery distance increases. Long-distance deliveries show higher uncertainty because travel time is more affected by traffic, route variation and external conditions.

Orders with missing distance information have the highest prediction error, showing that distance is an important feature for ETA estimation.

---

## Business Interpretation

The ETA model provides delivery predictions with an average error of approximately **5 minutes**, meaning a typical customer estimate may differ from the actual delivery time by around this amount.

The model is less reliable for long-distance deliveries and orders where distance information is unavailable. Additional real-time features such as traffic conditions, live rider location and restaurant workload could further improve prediction accuracy.

---

## Model Limitations

1. The model depends on historical order patterns and may not fully capture sudden changes such as traffic disruptions, weather changes or unusual demand spikes.

2. The model performs worse for long-distance and missing-distance orders, where delivery conditions are more variable and harder to predict.

---

---

# ETA Pipeline Artefact

The final ETA model pipeline was saved as:

`models/eta_pipeline.joblib`

The saved pipeline size is:

**4.55 MB**

The file size is below the required 25 MB limit.

SHA-256 hash:

`2970b17ee5a167c2e9168d5856da7209305b578b98c0a632fc2a1b7a908bee5f`

The pipeline can be loaded and used directly to predict delivery time for new orders.

The saved pipeline contains the complete feature engineering and preprocessing workflow, ensuring that the same transformation process is applied during inference.

Model files should never be loaded from untrusted sources because serialized objects may execute malicious code.